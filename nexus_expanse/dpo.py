"""Offline reference-anchored preference optimization over raw response bytes."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.dev_artifacts import atomic, atomic_bytes, digest
from benchmarks.gate_custody import EpochRun, prepare_directory, update, writer
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.jepa import state_hash
from nexus_expanse.livebench_eval import iter_jsonl
from nexus_expanse.snapshot_io import read_snapshot, snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import MAX_OUTPUT, MAX_PROMPT
from nexus_expanse.vicreg import VICReg, forward_with_pre_norm

MAX_PAIRS = 20_000
MAX_PAIR_FILE = 64 * 1024 * 1024


@dataclass(frozen=True)
class Pair:
    task_id: str
    prompt: bytes
    chosen: bytes
    rejected: bytes


def _hex_bytes(value, limit):
    if type(value) is not str or not 2 <= len(value) <= 2 * limit:
        raise ValueError("expected bounded raw byte hex")
    raw = bytes.fromhex(value)
    if raw.hex() != value.lower():
        raise ValueError("expected contiguous raw byte hex")
    return raw


def load_pairs(path):
    if not 0 < path.stat().st_size <= MAX_PAIR_FILE:
        raise ValueError("expected a bounded nonempty preference file")
    pairs, ids, seen = [], {}, set()
    for row in iter_jsonl(path):
        if set(row) != {"task_id", "prompt_hex", "chosen_hex", "rejected_hex"} or len(pairs) >= MAX_PAIRS:
            raise ValueError("invalid preference row or pair count")
        task = row["task_id"]
        if type(task) is not str or not 1 <= len(task) <= 512:
            raise ValueError("expected a bounded task ID")
        prompt = _hex_bytes(row["prompt_hex"], MAX_PROMPT)
        chosen, rejected = (_hex_bytes(row[key], MAX_OUTPUT) for key in ("chosen_hex", "rejected_hex"))
        if chosen == rejected or ids.setdefault(task, prompt) != prompt:
            raise ValueError("preference rows require distinct responses and one prompt per task ID")
        identity = (prompt, chosen, rejected)
        if identity not in seen:
            pairs.append(Pair(task, prompt, chosen, rejected))
            seen.add(identity)
    if not pairs:
        raise ValueError("empty preference file")
    return tuple(pairs)


def plan_epochs(pairs, epochs, max_repeat_per_task, seed):
    if not 1 <= epochs <= max_repeat_per_task <= 64:
        raise ValueError("epochs must be in 1..max-repeat-per-task (at most 64)")
    groups = {}
    for index, pair in enumerate(pairs):
        # Aliasing the ID cannot multiply exposure to identical prompts.
        groups.setdefault(pair.prompt, []).append(index)
    plans = []
    for epoch in range(epochs):
        order = [indices[epoch % len(indices)] for indices in groups.values()]
        random.Random(seed + epoch).shuffle(order)
        plans.append(tuple(order))
    return tuple(plans)


def response_batch(pairs, context, device):
    responses = [(pair.prompt, raw) for pair in pairs for raw in (pair.chosen, pair.rejected)]
    width = max(len(prompt) + len(raw) - 1 for prompt, raw in responses)
    if width > context:
        raise ValueError("a prompt and response exceed the reference model context")
    tokens = torch.zeros((len(responses), width + 1), dtype=torch.long)
    keep = torch.zeros((len(responses), width), dtype=torch.bool)
    for i, (prompt, raw) in enumerate(responses):
        size = len(prompt) + len(raw)
        tokens[i, :size] = torch.tensor(list(prompt + raw))
        keep[i, len(prompt) - 1:size - 1] = True
    return tokens[:, :-1].to(device), tokens[:, 1:].to(device), keep.to(device)


def response_scores(model, pairs, *, vicreg=None):
    inputs, targets, keep = response_batch(pairs, model.max_seq_len, model.emb.weight.device)
    if vicreg is not None and vicreg.weight:
        outputs, hidden = forward_with_pre_norm(model, inputs, padded=True)
        penalty = vicreg.penalty(hidden, keep)
    else:
        outputs, penalty = model.forward_neural(inputs), 0.0
    logits = outputs[0]
    logp = logits.float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    sums = logp.masked_fill(~keep, 0).sum(dim=-1, dtype=torch.float64).reshape(-1, 2)
    return sums, penalty


@torch.inference_mode()
def precompute_reference(payload, pairs):
    model = NexusExpanseUnified.restore(payload).backbone
    # Return plain scalars. Reference weights and activations leave scope here.
    return [response_scores(model, (pair,))[0][0].tolist() for pair in pairs]


def cached_reference(directory, payload, pairs, pair_sha):
    identity = dict(schema="nexus-dpo-reference-v1", snapshot_sha256=sha256(payload).hexdigest(),
                    pairs_sha256=pair_sha)
    path = directory / "reference.json"
    with writer(directory, "reference"):
        if not path.exists():
            atomic(path, dict(identity=identity, scores=precompute_reference(payload, pairs)))
        if path.stat().st_size > MAX_PAIR_FILE:
            raise ValueError("oversized reference score checkpoint")
        raw = path.read_bytes()
        data = json.loads(raw)
        if type(data) is not dict or set(data) != {"identity", "scores"} or data["identity"] != identity:
            raise ValueError("reference score checkpoint does not match snapshot and pairs")
        scores = data["scores"]
        if (type(scores) is not list or len(scores) != len(pairs)
                or any(type(row) is not list or len(row) != 2
                       or any(type(v) not in (int, float) or not math.isfinite(v) or v > 0 for v in row)
                       for row in scores)):
            raise ValueError("invalid reference log probabilities")
        return scores, sha256(raw).hexdigest()


def objective(scores, reference, chosen_lengths, *, beta, sft_weight):
    winner_nll = (-scores[:, 0] / chosen_lengths).mean()
    if reference is None:
        return winner_nll
    relative = (scores[:, 0] - scores[:, 1]) - (reference[:, 0] - reference[:, 1])
    return -F.logsigmoid(beta * relative).mean() + sft_weight * winner_nll


def optimize_batch(model, optimizer, pairs, reference, *, beta, sft_weight, vicreg=None):
    optimizer.zero_grad(set_to_none=True)
    scores, penalty = response_scores(model, pairs, vicreg=vicreg)
    lengths = scores.new_tensor([len(pair.chosen) for pair in pairs])
    fixed = None if reference is None else scores.new_tensor(reference)
    return update(model, optimizer, objective(scores, fixed, lengths, beta=beta, sft_weight=sft_weight) + penalty)


def _policy(payload, device):
    return NexusExpanseUnified.restore(payload).backbone.requires_grad_(True).to(device)


def train(args):
    if (not math.isfinite(args.beta) or args.beta <= 0
            or not math.isfinite(args.sft_weight) or args.sft_weight < 0):
        raise ValueError("beta must be finite and positive and SFT weight finite and nonnegative")
    if args.snapshot_quant != "fp32" and args.save_snapshot is None:
        raise ValueError("--snapshot-quant requires --save-snapshot")
    if args.save_snapshot is not None and args.save_snapshot.exists():
        raise FileExistsError(args.save_snapshot)
    if scaling.git("status", "--porcelain"):
        raise ValueError("train-dpo requires a clean committed checkout")
    vicreg = VICReg(weight=args.vicreg_weight)
    pair_sha = digest(args.pairs_jsonl)
    pairs = load_pairs(args.pairs_jsonl)
    if pair_sha != digest(args.pairs_jsonl):
        raise ValueError("preference file changed while loading")
    epochs = args.max_repeat_per_task if args.epochs is None else args.epochs
    plans = plan_epochs(pairs, epochs, args.max_repeat_per_task, args.seed)
    steps = math.ceil(len(plans[0]) / args.batch_size)
    directory = prepare_directory(args.directory, scaling.ROOT)
    payload = read_snapshot(args.init_snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = scaling.device_for(args.device, "fp32")
    with forbid_donor_forward() as guard:
        references, reference_sha = cached_reference(directory, payload, pairs, pair_sha)
        model = _policy(payload, device)
        # Restore a deterministic RNG after constructing the policy model.
        torch.manual_seed(args.seed)
        optimizer = (scaling.MuonAdamW(model, lr=args.lr, muon_lr=args.muon_lr, momentum=args.muon_momentum)
                     if args.optimizer == "muon" else torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01))
        identity = dict(source_sha=scaling.git("rev-parse", "HEAD").decode().strip(),
                        pairs_sha256=pair_sha, init_snapshot_sha256=sha256(payload).hexdigest(),
                        reference_sha256=reference_sha, seed=args.seed, epochs=epochs, batch_size=args.batch_size,
                        max_repeat_per_task=args.max_repeat_per_task, beta=args.beta, sft_weight=args.sft_weight,
                        optimizer=args.optimizer, lr=args.lr, vicreg_weight=args.vicreg_weight, device=str(device),
                        torch=str(torch.__version__))
        if args.optimizer == "muon":
            identity.update(muon_lr=args.muon_lr, muon_momentum=args.muon_momentum)
        spec = EpochRun(directory, "dpo", identity, epochs, steps, device=device)

        def epoch(number):
            # Use native eval geometry and disable dropout while keeping autograd enabled.
            model.eval()
            order = plans[number - 1]
            losses = []
            for start in range(0, len(order), args.batch_size):
                batch = order[start:start + args.batch_size]
                losses.append(optimize_batch(model, optimizer, [pairs[i] for i in batch], [references[i] for i in batch],
                                             beta=args.beta, sft_weight=args.sft_weight, vicreg=vicreg))
            return losses

        def cold(path):
            started = perf_counter()
            restored = _policy(payload, torch.device("cpu"))
            restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            return state_hash(restored), perf_counter() - started, scaling.peak_rss()

        result = None
        initial = state_hash(model)
        while result is None:
            result = spec.advance(model, optimizer, args.epoch_limit or epochs, epoch, cold,
                                  lambda: dict(donor_forward_calls=guard.donor_forward_calls), initial)
            if args.epoch_limit is not None:
                break
        report = dict(command="train-dpo", completed=result is not None, reference_sha256=reference_sha,
                      pairs=len(pairs), tasks_per_epoch=len(plans[0]), max_repeat_per_task=args.max_repeat_per_task,
                      donor_forward_calls=guard.donor_forward_calls)
        if result is not None:
            report.update(neural_state_sha256=result["final_hash"], steps=result["steps"])
            if args.save_snapshot is not None:
                unified = NexusExpanseUnified.restore(payload)
                unified.backbone.load_state_dict(torch.load(spec.checkpoint, map_location="cpu", weights_only=True))
                unified.reset_context()
                unified.snapshot_quant = "fp32"
                snapshot, checks = snapshot_checks(unified, snapshot_quant=args.snapshot_quant)
                atomic_bytes(args.save_snapshot, snapshot)
                report.update(saved_snapshot=str(args.save_snapshot), snapshot_sha256=sha256(snapshot).hexdigest(),
                              **checks)
        return report
