"""Phase 159 standalone raw-byte training prototype; no Nexus runtime imports."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

CUTS = (.30, .45, .60, .75)
ARMS = ("standard", "freezeout", "combined")
DOMAINS = ("prose", "code", "instruction", "math", "calibration")
SEEDS = (11, 23, 37, 53, 71)


def tiled_project(x, linear, activation=False):
    """Fixed 32-position CPU projection tiles avoid shape-dependent FP rounding."""
    pieces = []
    for tile in x.split(32, dim=1):
        n = tile.size(1)
        y = linear(F.pad(tile, (0, 0, 0, 32 - n)))
        if activation:
            y = torch.tanh(y) * .1
        pieces.append(y[:, :n])
    return torch.cat(pieces, dim=1)


class Residual(nn.Module):
    """Small causal lag mixer, NOT the production boundary-selective core."""
    def __init__(self, width):
        super().__init__()
        self.mix = nn.Linear(width * 2, width)

    def delta(self, x):
        lag = F.pad(x[:, :-1], (0, 0, 1, 0))
        return tiled_project(torch.cat((x, lag), -1), self.mix, activation=True)

    def forward(self, x):
        return x + self.delta(x)


class ByteModel(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.embedding = nn.Embedding(256, width)
        self.lower = nn.ModuleList(Residual(width) for _ in CUTS)
        self.upper = nn.ModuleList(Residual(width) for _ in range(12))
        self.head = nn.Linear(width, 256)

    def forward(self, ids, keep=None, drop_prob=0.):
        x = self.embedding(ids)
        for layer in self.lower:
            x = layer(x)
        for i, layer in enumerate(self.upper):
            if self.training and keep is not None and drop_prob:
                if keep[i]:
                    x = x + layer.delta(x) / (1. - drop_prob)
            else:
                x = layer(x)
        return tiled_project(x, self.head)


@dataclass(frozen=True)
class Config:
    steps: int = 32
    lr: float = .003
    freeze: bool = False
    drop_prob: float = 0.
    seed: int = 11

    def __post_init__(self):
        if self.steps < 1 or not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("invalid steps or learning rate")
        if not 0 <= self.drop_prob < 1:
            raise ValueError("drop probability must be in [0,1)")


class Trainer:
    """Fresh optimizer per arm. Embedding freezes with L1 to cut the graph."""
    def __init__(self, model, config):
        self.model, self.config = model, config
        if len(model.lower) != 4 or len(model.upper) != 12:
            raise ValueError("expected 4 lower and 12 upper blocks")
        if not all(p.requires_grad for p in model.parameters()):
            raise ValueError("start each arm from an unfrozen model")
        self.groups = [list(layer.parameters()) for layer in model.lower]
        self.groups[0] += list(model.embedding.parameters())
        self.groups.append(list(model.upper.parameters()) + list(model.head.parameters()))
        flat = [id(p) for group in self.groups for p in group]
        if len(flat) != len(set(flat)) or set(flat) != {id(p) for p in model.parameters()}:
            raise ValueError("shared or unassigned parameters: cannot freeze safely")
        self.optimizer = torch.optim.AdamW([{"params": g} for g in self.groups],
                                            lr=config.lr, foreach=False)
        self.cut_steps = tuple(math.ceil(config.steps * f) for f in CUTS)
        self.mask_rng = torch.Generator(device="cpu").manual_seed(config.seed + 10000)
        self.step_index = 0
        self.donor_forward_calls = 0  # no donor interface exists
        self.last_keep = (True,) * 12

    def schedule(self):
        if not self.config.freeze:
            return
        for i, cut in enumerate(self.cut_steps):
            if self.step_index >= cut:
                self.optimizer.param_groups[i]["lr"] = 0.
                for p in self.groups[i]:
                    p.grad = None
                    p.requires_grad_(False)
                    self.optimizer.state.pop(p, None)
            else:
                self.optimizer.param_groups[i]["lr"] = self.config.lr * (
                    1. + math.cos(math.pi * self.step_index / cut)) / 2.

    def train_batch(self, ids):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        self.schedule()
        if self.config.drop_prob:
            self.last_keep = tuple((torch.rand(12, generator=self.mask_rng) >=
                                    self.config.drop_prob).tolist())
            logits = self.model(ids[:, :-1], self.last_keep, self.config.drop_prob)
        else:
            logits = self.model(ids[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 256), ids[:, 1:].reshape(-1))
        loss.backward()
        self.optimizer.step()
        self.step_index += 1
        return float(loss.detach()) / math.log(2.)


@torch.inference_mode()
def bpb(model, rows):
    model.eval()
    total = count = 0
    for ids in rows:
        logits = model(ids[:, :-1])
        total += float(F.cross_entropy(logits.reshape(-1, 256), ids[:, 1:].reshape(-1),
                                       reduction="sum"))
        count += ids[:, 1:].numel()
    if not count:
        raise ValueError("empty evaluation")
    return total / (count * math.log(2.))


def pack_int8(model):
    """Prototype symmetric per-tensor snapshot; not Nexus's native codec."""
    result = {}
    for name, value in model.state_dict().items():
        v = value.detach().cpu().float()
        scale = float(v.abs().max()) / 127. or 1.
        result[name] = ((v / scale).round().clamp(-127, 127).to(torch.int8), scale)
    return result


def restore_int8(model, packed):
    model.load_state_dict({k: q.float() * s for k, (q, s) in packed.items()})
    return model


def smoke_corpus():
    """Synthetic disjoint UTF-8 lines; no protected anchor or benchmark data."""
    templates = {
        "prose": ("A heron crossed the misty lake at dawn.", "The fox slept beneath a cedar tree."),
        "code": ("def square(x): return x*x # python", "fn cube(x:i32)->i32 { x*x*x } // rust"),
        "instruction": ("Sort the blue cards before the red cards.", "Describe the route using three short clues."),
        "math": ("2+3=5", "4+5=9"),
        "calibration": ("Evidence is missing; say that you cannot tell.", "No source was supplied; report uncertainty."),
    }
    return {split: {d: [f"{i:02d} {templates[d][j]}\n" for i in range(8)]
                    for d in DOMAINS} for j, split in enumerate(("train", "heldout"))}


def prepare(corpus):
    """Validate actual UTF-8 byte share; reject shared 32-byte train/eval windows."""
    if set(corpus) != {"train", "heldout"}:
        raise ValueError("expected train and heldout")
    encoded = {}
    for split, domains in corpus.items():
        if set(domains) != set(DOMAINS):
            raise ValueError("five domains required")
        encoded[split] = {}
        for d, lines in domains.items():
            if not isinstance(lines, list) or not lines or any(not isinstance(s, str) for s in lines):
                raise ValueError("nonempty string lists required")
            rows = [s.encode("utf-8") for s in lines]
            if any(len(x) < 2 for x in rows):
                raise ValueError("each row needs >=2 bytes")
            encoded[split][d] = rows
    def windows(domains):
        return {row[i:i+32] for rows in domains.values() for row in rows
                for i in range(len(row)-31)}
    if windows(encoded["train"]) & windows(encoded["heldout"]):
        raise ValueError("shared train/heldout 32-byte window")
    if set(sum(encoded["train"].values(), [])) & set(sum(encoded["heldout"].values(), [])):
        raise ValueError("duplicate train/heldout row")
    # Batch same-length rows together without padding; every row sampled once/cycle.
    def batches(rows):
        groups = {}
        for row in rows:
            groups.setdefault(len(row), []).append(list(row))
        return [torch.tensor(group[i:i+4], dtype=torch.long) for group in groups.values()
                for i in range(0, len(group), 4)]
    train = [b for d in DOMAINS for b in batches(encoded["train"][d])]
    total = sum(len(r) for rs in encoded["train"].values() for r in rs)
    share = sum(map(len, encoded["train"]["math"])) / total
    if share > .15:
        raise ValueError("math byte cap exceeded")
    labels = [d for d in DOMAINS for _ in batches(encoded["train"][d])]
    return train, labels, {d: batches(encoded["heldout"][d]) for d in DOMAINS}, share


def benchmark(corpus=None, steps=32, seconds=.25, seeds=SEEDS, drop_prob=.20):
    """CPU smoke comparison; timer includes updates, not setup/evaluation.

    Match step count or fixed time budget separately. Same planned freeze horizon
    in both regimes. Each seed shares initialization and cyclic batch ordering.
    """
    if steps < 1 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid benchmark budget")
    corpus = smoke_corpus() if corpus is None else corpus
    Config(steps=steps, drop_prob=drop_prob)
    train, labels, heldout, share = prepare(corpus)
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        initial = ByteModel().state_dict()
        shuffled = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed)).tolist()
        # Math last in each full cycle guarantees the cap at every batch prefix.
        order = sorted(shuffled, key=lambda i: labels[i] == "math")
        for regime in ("steps", "wall"):
            # Rotate order by seed/regime to reduce systematic timing bias.
            rotation = (seed + (regime == "wall")) % 3
            for arm in ARMS[rotation:] + ARMS[:rotation]:
                model = ByteModel()
                model.load_state_dict(initial)
                trainer = Trainer(model, Config(steps, freeze=arm != "standard",
                                                drop_prob=drop_prob if arm == "combined" else 0., seed=seed))
                n = seen = math_bytes = 0
                started = time.perf_counter()
                while (n < steps if regime == "steps" else time.perf_counter() - started < seconds):
                    idx = order[n % len(order)]
                    batch = train[idx]
                    new_math = math_bytes + (batch.numel() if labels[idx] == "math" else 0)
                    if new_math * 100 > (seen + batch.numel()) * 15:
                        raise RuntimeError("actual math byte cap exceeded before update")
                    trainer.train_batch(batch)
                    seen += batch.numel()
                    math_bytes = new_math
                    n += 1
                elapsed = time.perf_counter() - started
                scores = {d: bpb(model, heldout[d]) for d in DOMAINS}
                rows.append(dict(seed=seed, regime=regime, arm=arm, steps=n, seconds=elapsed,
                                 raw_bytes=seen, math_share=math_bytes / seen if seen else None,
                                 bpb=scores, donor_forward_calls=trainer.donor_forward_calls))
    return dict(scope="synthetic smoke only" if corpus == smoke_corpus() else "custom exploratory",
                torch_version=str(torch.__version__), threads=torch.get_num_threads(),
                corpus_sha256=hashlib.sha256(json.dumps(corpus, sort_keys=True).encode()).hexdigest(),
                corpus_math_share=share, planned_steps=steps, wall_budget=seconds,
                drop_prob=drop_prob, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=.25)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--layer-drop-prob", type=float, default=.20)
    parser.add_argument("--corpus", help="optional JSON with train/heldout five-domain string lists")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    corpus = None
    if args.corpus:
        with open(args.corpus, encoding="utf-8") as stream:
            corpus = json.load(stream)
    print(json.dumps(benchmark(corpus, args.steps, args.seconds, drop_prob=args.layer_drop_prob), indent=2))
