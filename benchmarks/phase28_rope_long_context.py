"""Frozen offline RoPE engineering checks and five-seed length comparison."""

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import platform
import random
from statistics import mean
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate17_gpu_scaling_harness import Geometry, git, model_for
from benchmarks.gate_custody import peak_rss
from benchmarks.phase13_warmstart_train import cli
from benchmarks.phase23_snapshot_finetune import exact_snapshot
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.jepa import state_hash
from scripts.prepare_gpu_corpus import assert_disjoint

BASE = "f88539bca8d464c74ef841f0c03b4335724c0eca"
PREREG = "docs/PHASE28_ROPE_LONG_CONTEXT_PREREG.md"
SEEDS = tuple(range(3901, 3906))
CONTEXT = 256
LENGTHS = (256, 512, 1024)
STEPS = 80
BATCH = 4
TAIL = 32
DOMAINS = ("prose", "code", "table")
SYMBOLS = b"ABCD"
CPU = torch.device("cpu")


def geometry(seed, length=CONTEXT, **kwargs):
    return Geometry(seed, 32, length, 1, STEPS, BATCH, 1, **kwargs)


def make_model(config, *, sdpa=True):
    return model_for(config, "causal_attention_skill", CPU, use_sdpa=sdpa)


def record(rng, domain, label, length):
    """Generate a length-matched document with a remote cue and response."""
    raw = bytearray(domain.encode() + b":" + SYMBOLS[label:label + 1] + f" {rng.getrandbits(64):016x}\n".encode())
    cue_position = len(domain) + 1
    answer = b"\nreturn=" + SYMBOLS[label:label + 1] * 16 + b"\n"
    body_length = length + 1 - len(answer)
    while len(raw) < body_length:
        number = rng.getrandbits(64)
        if domain == "prose":
            line = f"Note {number:016x} follows.\n"
        elif domain == "code":
            line = f"entry = 0x{number:016x}\n"
        else:
            line = f"entry,{number:016x},ok\n"
        raw.extend(line.encode())
    raw = bytes(raw[:body_length]) + answer
    counter = raw[:cue_position] + SYMBOLS[(label + 1) % 4:(label + 1) % 4 + 1] + raw[cue_position + 1:]
    return raw, counter


def fixture(seed):
    fit_rng, check_rng = random.Random(seed), random.Random(seed + 10_000)
    fit = [record(fit_rng, domain, i % 4, CONTEXT)[0] for domain in DOMAINS for i in range(32)]
    held = {length: [record(check_rng, domain, i, length) for domain in DOMAINS for i in range(4)]
            for length in LENGTHS}
    test = [raw for cases in held.values() for raw, _ in cases]
    if len(set(fit + test)) != len(fit + test):
        raise ValueError("FIT and CHECK records are not unique")
    assert_disjoint(fit, {"CHECK": b"".join(test)})
    return fit, held


def tokens(raw):
    return torch.tensor([list(row) for row in raw], dtype=torch.long)


def train_pair(seed, rows):
    learned = make_model(geometry(seed))
    rope = make_model(geometry(seed, pos_encoding="rope"))
    rope.load_state_dict({k: v for k, v in learned.state_dict().items() if k != "pos_emb.weight"})
    initial_hashes = [state_hash(model) for model in (learned, rope)]
    order = random.Random(seed + 20_000)
    batches = [rows[order.sample(range(len(rows)), BATCH)] for _ in range(STEPS)]
    for model in (learned, rope):
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_neural(batch[:, :-1])[0]
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
    return learned, rope, initial_hashes


@torch.inference_mode()
def held_bpb(model, data, targets):
    seen = data[:, :-1]
    if model.pos_encoding == "learned" and seen.shape[1] > CONTEXT:
        windows = seen.unfold(1, CONTEXT, 1)[:, -TAIL:].reshape(-1, CONTEXT)
        logits = torch.cat([model.forward_neural(block)[0][:, -1] for block in windows.split(16)])
        logits = logits.reshape(len(data), TAIL, 256)
    else:
        logits = model.forward_neural(seen)[0][:, -TAIL:]
    bits = -logits.double().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1) / math.log(2)
    return dict(pooled=bits.mean().item(),
                domains={domain: subset.mean().item() for domain, subset in zip(DOMAINS, bits.chunk(3), strict=True)})


def score(seed):
    fit, held = fixture(seed)
    learned, rope, initial_hashes = train_pair(seed, tokens(fit))
    rows = {}
    for length, cases in held.items():
        clean, ablated = zip(*cases, strict=True)
        scaled = make_model(geometry(seed, pos_encoding="rope", rope_scale=length / CONTEXT)).eval()
        scaled.load_state_dict(rope.state_dict())
        clean = tokens(clean)
        targets = clean[:, -TAIL:]
        a = held_bpb(learned, clean, targets)
        b = held_bpb(scaled, clean, targets)
        c = held_bpb(scaled, tokens(ablated), targets)
        rows[str(length)] = dict(learned=a, rope=b, rope_cue_counterfactual=c,
                                 rope_minus_learned=b["pooled"] - a["pooled"],
                                 cue_penalty=c["pooled"] - b["pooled"])
    return dict(seed=seed, scores=rows, fit_sha256=hashlib.sha256(b"".join(fit)).hexdigest(),
                check_sha256={str(length): hashlib.sha256(b"".join(x for x, _ in rows)).hexdigest()
                              for length, rows in held.items()},
                initial_hashes=initial_hashes, final_hashes=[state_hash(model) for model in (learned, rope)])


def verdict(rows):
    wins = {str(n): sum(r["scores"][str(n)]["rope_minus_learned"] <= -0.01 for r in rows) for n in LENGTHS}
    deltas = {str(n): mean(r["scores"][str(n)]["rope_minus_learned"] for r in rows) for n in LENGTHS}
    penalties = {str(n): mean(r["scores"][str(n)]["cue_penalty"] for r in rows) for n in LENGTHS}
    noninferior = deltas["256"] <= 0.10
    long_lengths = ("512", "1024")
    passed = noninferior and all(wins[k] >= 4 and penalties[k] >= 0.01 for k in long_lengths)
    mixed = noninferior and any(wins[k] >= 3 for k in long_lengths)
    return dict(status="PASS" if passed else "MIXED" if mixed else "FAIL", wins=wins,
                mean_rope_minus_learned=deltas, mean_cue_penalty=penalties, noninferior=noninferior)


@torch.inference_mode()
def prefix_probes():
    maxima = {length: 0.0 for length in (32, 64, 128)}
    failures = {length: [] for length in maxima}
    for seed in range(100):
        model = make_model(geometry(seed, 32, pos_encoding="rope", rope_scale=4.0), sdpa=bool(seed % 2)).eval()
        generator = torch.Generator().manual_seed(seed)
        for length in maxima:
            cut = length // 2
            raw = torch.randint(256, (1, length), generator=generator)
            unrelated = raw.clone()
            unrelated[:, cut:] = (raw[:, cut:] + 91) % 256
            a = model.forward_neural(raw)[:2]
            b = model.forward_neural(raw[:, :cut])[:2]
            c = model.forward_neural(unrelated)[:2]
            delta = max((x[:, :cut] - y[:, :cut]).abs().max().item()
                        for reference in (b, c) for x, y in zip(a, reference, strict=True))
            maxima[length] = max(maxima[length], delta)
            if delta:
                failures[length].append(seed)
    return dict(seeds=100, max_diff=maxima, failures=failures)


@torch.inference_mode()
def cache_probe():
    model = make_model(geometry(3900, pos_encoding="rope", rope_scale=4.0)).eval()
    generator = torch.Generator().manual_seed(3900)
    common = torch.randint(256, (1, 249), generator=generator).expand(4, -1)
    raw = torch.cat((common, torch.randint(256, (4, 776), generator=generator)), dim=1)
    expected = model.forward_neural(raw[:, :1024])[0]
    rolled = model.forward_neural(raw[:, 1:])[0][:, -1:]
    expected = torch.cat((expected, rolled), dim=1)
    scalar = model.new_kv_cache()
    scalar_logits = torch.stack([scalar.append(int(byte)) for byte in raw[0]])
    # Start the actual race at the shared prompt; the scalar comparison above is independent.
    scalar.rebuild(common[0].tolist())
    batch = scalar.fork_candidates(4)
    batched_logits = torch.stack([batch.append(column.tolist()) for column in raw[:, 249:].T], dim=1)
    return dict(training_context=CONTEXT, max_position=1024, lanes=4,
                scalar_max_diff=(scalar_logits - expected[0]).abs().max().item(),
                batch_max_diff=(batched_logits - expected[:, 249:]).abs().max().item())


def cold_resume(root):
    train, held = root / "fit.bin", root / "check.bin"
    train.write_bytes(b"".join(record(random.Random(i), "prose", i % 4, 256)[0] for i in range(4)))
    held.write_bytes(record(random.Random(42), "table", 0, 256)[0])
    results = []
    for limit in (1, 2):
        run, archive = root / f"run-{limit}", root / f"unified-{limit}.pt"
        command = ("train", "--train-file", train, "--eval-file", held, "--context", 16,
                   "--directory", run, "--device", "cpu", "--dim", 32, "--epochs", 2, "--epoch-limit", limit,
                   "--steps-per-epoch", 2, "--batch-per-domain", 1, "--eval-blocks", 1,
                   "--use-sdpa", "--pos-encoding", "rope", "--rope-base", 12000, "--rope-scale", 4)
        if limit == 1:
            cli(*command)
        export = cli(*command, "--save-snapshot", archive, "--snapshot-quant", "int8")
        receipt = json.loads((run / "gate17.json").read_bytes())
        results.append(dict(export=export, receipt=receipt, archive_sha256=digest(archive)))
    a, b = results
    pids = {epoch["telemetry"]["worker_pid"] for epoch in a["receipt"]["epochs"]}
    exact = (
        len(pids) == 2 and a["archive_sha256"] == b["archive_sha256"]
        and a["receipt"]["final_hash"] == b["receipt"]["final_hash"]
        and [r["sha256"] for r in a["receipt"]["epochs"]] == [r["sha256"] for r in b["receipt"]["epochs"]]
        and all(r["receipt"]["cold_equal"] and exact_snapshot(r["export"]) for r in results)
    )
    calls = sum(r["receipt"]["fresh_evaluation"]["donor_forward_calls"] + r["export"]["donor_forward_calls"]
                for r in results)
    return dict(exact_resume=exact, donor_forward_calls=calls, runs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    intent = out.with_suffix(".intent.json")
    head = git("rev-parse", "HEAD").decode().strip()
    if (out.is_relative_to(ROOT) or out.exists() or intent.exists() or git("status", "--porcelain")
            or git("rev-parse", "HEAD^").decode().strip() != BASE or not git("ls-tree", head, PREREG)):
        parser.error("run the clean Phase 28 preregistration commit with a fresh external output")
    binding = dict(base=BASE, source_commit=head, source_tree=git("rev-parse", "HEAD^{tree}").decode().strip(),
                   prereg_sha256=digest(ROOT / PREREG))
    atomic(intent, binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    with forbid_donor_forward() as guard, tempfile.TemporaryDirectory(prefix="phase28-rope-") as tmp:
        prefix, cache, resume = prefix_probes(), cache_probe(), cold_resume(Path(tmp))
        rows = []
        for seed in SEEDS:
            rows.append(score(seed))
            print(f"Scored Phase 28 seed {seed}", flush=True)
    calls = guard.donor_forward_calls + resume["donor_forward_calls"]
    engineering = ("PASS" if not any(prefix["max_diff"].values()) and not cache["scalar_max_diff"]
                   and not cache["batch_max_diff"] and resume["exact_resume"] and not calls else "FAIL")
    science = verdict(rows)
    if git("rev-parse", "HEAD").decode().strip() != head or git("status", "--porcelain"):
        parser.error("the scored source changed")
    result = dict(schema="nexus.phase28-rope-long-context.v1", **binding, offline=True, engineering=engineering,
                  scientific=science, prefix=prefix, cache=cache, resume=resume, seeds=rows,
                  donor_forward_calls=calls, torch=str(torch.__version__), platform=platform.platform(),
                  threads=torch.get_num_threads(), wall_seconds=time.perf_counter()-started, peak_rss_bytes=peak_rss())
    atomic(out, result)
    print(json.dumps(dict(engineering=engineering, scientific=science, donor_forward_calls=calls)))
    if engineering != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
