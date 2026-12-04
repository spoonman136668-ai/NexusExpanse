"""Frozen CPU development comparison for boundary-only sparse upper FFNs."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase57_harbor_bridge import parity
from benchmarks.phase65_boundary_compute_gate import cli_parity, training_parity
from benchmarks.phase65_corpus import DOMAINS, WEIGHTS, build
from benchmarks.prefix_causality_dev import run_boundary
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified

BASE = "54c243dfbffe9a9f3efff72e38706d9640ffb7b0"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE68_BOUNDARY_UPPER_MOE_PREREG.md"
MANIFEST = ROOT / "docs/PHASE65_CORPUS_MANIFEST.json"
SEEDS = range(8001, 8006)
STEPS, CONTEXT, LONG_CONTEXT = 64, 48, 256


def batches(seed, fit):
    rng = random.Random(f"phase65-batches:{seed}")
    result = []
    for _ in range(STEPS):
        batch = []
        for domain, raw in fit.items():
            for _ in range(WEIGHTS[domain] // 5):
                start = rng.randrange(len(raw) - CONTEXT)
                batch.append(list(raw[start:start + CONTEXT + 1]))
        result.append(torch.tensor(batch))
    return result


def init(seed, enabled):
    torch.manual_seed(seed)
    return NexusExpanseByteCore(
        dim=64, n_layers=4, n_heads=4, ffn_mult=2, max_seq_len=LONG_CONTEXT, dropout=0.0,
        enable_skip=False, use_sdpa=True, boundary_upper_start=2, ffn_kind="dense",
        upper_moe_experts=8 if enabled else 0,
    )


def step(model, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    logits, _, aux, _ = model.forward_neural(batch[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
    (loss + aux if model.upper_moe_experts else loss).backward()
    optimizer.step()


def train(seed, enabled, fit_batches, count, *, timed):
    model = init(seed, enabled)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    durations = []
    for batch in fit_batches[:count]:
        start = time.perf_counter_ns()
        step(model, optimizer, batch)
        if timed:
            durations.append(time.perf_counter_ns() - start)
    return model, durations


@torch.inference_mode()
def measure(model, check):
    model.eval()
    by_domain = {}
    total_nll = 0.0
    total_targets = 0
    for domain, raw in check.items():
        rows = [raw[start:start + CONTEXT + 1] for start in range(0, len(raw) - 1, CONTEXT)]
        data = torch.tensor([list(row.ljust(CONTEXT + 1, b"\0")) for row in rows])
        keep = torch.arange(CONTEXT)[None] < torch.tensor([len(row) - 1 for row in rows])[:, None]
        nll, count = 0.0, int(keep.sum())
        for group, active in zip(data.split(16), keep.split(16), strict=True):
            logits = model.forward_neural(group[:, :-1])[0]
            nll += float(F.cross_entropy(logits[active], group[:, 1:][active], reduction="sum"))
        by_domain[domain] = nll / (count * math.log(2))
        total_nll += nll
        total_targets += count
    return dict(aggregate=total_nll / (total_targets * math.log(2)), domains=by_domain, bytes=total_targets)


@torch.inference_mode()
def verification(model):
    raw, checks = snapshot_checks(
        NexusExpanseUnified(model, default_model().reader.counts), snapshot_quant="int8",
    )
    reference, fast = [
        NexusExpanseUnified.restore(raw, fast_kv_cache=flag) for flag in (False, True)
    ]
    observed = bytes(range(96))
    full = reference.forward_neural(torch.tensor([list(observed)]))[0][0]
    max_diff = 0.0
    for index, byte in enumerate(observed):
        max_diff = max(max_diff, *(float((full[index] - runner.stream.append(byte)).abs().max())
                                   for runner in (reference, fast)))
    return dict(snapshot_sha256=hashlib.sha256(raw).hexdigest(), checks=checks,
                cached_max_diff=max_diff, int8_exact=reference.snapshot(snapshot_quant="int8") == raw)


@torch.inference_mode()
def routing_and_cache(control, candidate, check):
    split = candidate.boundary_upper_start
    layers = [layer.ffn for layer in candidate.layers[split:]]
    counts = torch.zeros((len(layers), 8), dtype=torch.int64)
    entropy = torch.zeros(len(layers), dtype=torch.float64)
    cases = {}

    def collect(index):
        def hook(module, inputs):
            probs, _, selected = module.routing(inputs[0])
            counts[index].add_(selected.flatten().bincount(minlength=8))
            entropy[index] += -(probs * probs.clamp_min(1e-30).log()).sum().double()
        return hook

    handles = [layer.register_forward_pre_hook(collect(index)) for index, layer in enumerate(layers)]
    try:
        for domain, raw in check.items():
            observed = raw[:LONG_CONTEXT + 16]
            dense, sparse = control.new_kv_cache(), candidate.new_kv_cache()
            dense.rebuild(observed)
            sparse.rebuild(observed)
            cases[domain] = dict(dense_bytes=dense.tensor_bytes, moe_bytes=sparse.tensor_bytes,
                                 dense_slots=dense.upper_slots, moe_slots=sparse.upper_slots)
    finally:
        for handle in handles:
            handle.remove()

    all_counts = counts.sum(0)
    shares = (all_counts.double() / all_counts.sum()).tolist()
    layer_shares = (counts.double() / counts.sum(1, keepdim=True)).tolist()
    layer_entropy = (entropy / (counts.sum(1) / 2)).tolist()
    zero_extra = all(row["dense_bytes"] == row["moe_bytes"] and row["dense_slots"] == row["moe_slots"]
                     for row in cases.values())
    return dict(shares=shares, layer_shares=layer_shares, assignments=all_counts.tolist(),
                entropy_nats=float(entropy.sum() / (all_counts.sum() / 2)), layer_entropy_nats=layer_entropy,
                cache=cases, zero_extra_kv=zero_extra)


def capacity(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    width = model.dim
    upper = [layer.ffn for layer in model.layers[model.boundary_upper_start:]]
    if model.upper_moe_experts:
        inactive = sum(sum(p.numel() for p in expert.parameters())
                       for layer in upper for expert in layer.experts[layer.top_k:])
        macs = sum(2 * width * layer.expert_hidden * layer.top_k for layer in upper)
    else:
        inactive = 0
        macs = sum(2 * width * layer.fc1.out_features for layer in upper)
    return dict(total_params=total, active_params=total - inactive, active_upper_ffn_macs=macs)


def boundary_flag_off(work, parent):
    fixture = """
import sys
from pathlib import Path
import torch
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.cli import default_model
from nexus_expanse.unified import NexusExpanseUnified
torch.manual_seed(68)
model = NexusExpanseByteCore(dim=32, ffn_mult=2, n_layers=2, max_seq_len=16,
                           ffn_kind="dense", boundary_upper_start=1)
runtime = NexusExpanseUnified(model, default_model().reader.counts)
root = Path(sys.argv[1])
with torch.inference_mode():
    torch.save(runtime.forward_neural(torch.arange(22)[None])[0], root / "logits.pt")
(root / "int8.pt").write_bytes(runtime.snapshot(snapshot_quant="int8"))
(root / "fp32.pt").write_bytes(runtime.snapshot())
"""
    parent_out, candidate_out = work / "phase65", work / "phase68"
    for root, destination in ((parent, parent_out), (ROOT, candidate_out)):
        destination.mkdir()
        subprocess.run([sys.executable, "-c", fixture, str(destination)], cwd=root, check=True)
    exact = {"phase65_" + name: (parent_out / name).read_bytes() == (candidate_out / name).read_bytes()
             for name in ("fp32.pt", "int8.pt", "logits.pt")}
    exact.update({"phase65_" + command: result for command, result
                  in parity(work, parent, parent_out / "int8.pt").items()})
    return exact


def compare_seed(seed, fit, check):
    fit_batches = batches(seed, fit)
    order = (False, True) if seed % 2 else (True, False)
    # Warm libraries equally on disposable models before collecting measurements.
    for enabled in order:
        train(seed, enabled, fit_batches, 2, timed=False)
    arms = {enabled: train(seed, enabled, fit_batches, STEPS, timed=True) for enabled in order}
    budget = min(sum(times) for _, times in arms.values())
    results = []
    for enabled in (False, True):
        model, times = arms[enabled]
        elapsed, updates = 0, 0
        for duration in times:
            if elapsed + duration > budget:
                break
            elapsed += duration
            updates += 1
        steps_report = measure(model, check)
        if updates == STEPS:
            timed_report = steps_report
        else:
            replay, _ = train(seed, enabled, fit_batches, updates, timed=False)
            timed_report = measure(replay, check)
        results.append(dict(**capacity(model), seconds=sum(times) / 1e9,
                            step_times_ns=times, equal_steps=steps_report, equal_wall=timed_report,
                            wall_updates=updates, wall_elapsed_ns=elapsed))
    baseline, candidate = results
    routing = routing_and_cache(arms[False][0], arms[True][0], check)
    review = verification(arms[True][0])
    ratio = candidate["seconds"] / baseline["seconds"]
    deltas = {condition: {
        "aggregate": candidate[condition]["aggregate"] - baseline[condition]["aggregate"],
        **{domain: candidate[condition]["domains"][domain] - baseline[condition]["domains"][domain]
           for domain in DOMAINS},
    } for condition in ("equal_steps", "equal_wall")}
    protected = ("prose", "code", "instruction")
    criteria = dict(
        equal_steps=deltas["equal_steps"]["aggregate"] <= -0.03,
        protected_domains=all(deltas["equal_steps"][domain] <= 0.0 for domain in protected),
        utilization=max(routing["shares"]) <= .35 and sum(share >= .05 for share in routing["shares"]) >= 6,
        speed=ratio <= 1.25,
        no_extra_kv=routing["zero_extra_kv"],
        matched_macs=baseline["active_upper_ffn_macs"] == candidate["active_upper_ffn_macs"],
        exact_replay=review["cached_max_diff"] == 0.0 and review["int8_exact"],
    )
    return dict(seed=seed, baseline=baseline, moe=candidate, shared_wall_budget_ns=budget,
                steps=STEPS, step_time_ratio=ratio, bpb_deltas=deltas, verification=review,
                routing=routing,
                criteria=criteria, passed=all(criteria.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    args = parser.parse_args()
    out, release, parent = args.out.resolve(), args.release.resolve(), args.parent.resolve()
    if (git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(release, "rev-parse", "HEAD") != RELEASE or git(release, "status", "--porcelain")
            or git(parent, "rev-parse", "HEAD") != BASE or git(parent, "status", "--porcelain")
            or out.is_relative_to(ROOT) or out.exists() or out.with_suffix(".intent.json").exists()):
        parser.error("use a clean frozen child of the docs baseline and a new external receipt")
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0")
    binding = dict(source_commit=git(ROOT, "rev-parse", "HEAD"), source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   release_commit=RELEASE, base_commit=BASE, protocol_sha256=digest(PROTOCOL),
                   runner_sha256=digest(Path(__file__)), manifest_sha256=digest(MANIFEST))
    fit, check, manifest = build()
    if manifest != json.loads(MANIFEST.read_bytes()):
        raise ValueError("corpus differs from the preregistered manifest")
    atomic(out.with_suffix(".intent.json"), binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="phase68-") as tmp:
        flag_off = cli_parity(Path(tmp), release, os.environ.copy())
        flag_off.update(training_parity(Path(tmp), release))
        boundary_work = Path(tmp) / "boundary"
        boundary_work.mkdir()
        flag_off.update(boundary_flag_off(boundary_work, parent))
    prefix = dict(dense=run_boundary(), moe=run_boundary(moe=True))
    with forbid_donor_forward() as guard:
        rows = []
        for seed in SEEDS:
            row = compare_seed(seed, fit, check)
            rows.append(row)
            print(json.dumps({key: row[key] for key in ("seed", "step_time_ratio", "bpb_deltas", "criteria")}), flush=True)
    passes = sum(row["passed"] for row in rows)
    eng = all(row["max_diff"] == 0.0 for row in prefix.values()) and all(flag_off.values()) and guard.donor_forward_calls == 0
    aggregate = {condition: {
        key: sum(row["bpb_deltas"][condition][key] for row in rows) / len(rows)
        for key in ("aggregate", *DOMAINS)
    } for condition in ("equal_steps", "equal_wall")}
    atomic(out, dict(schema="nexus-phase68-boundary-upper-moe-dev-v1", **binding,
                     device="cpu", torch=str(torch.__version__), threads=1, prefix=prefix, flag_off=flag_off,
                     corpus=manifest, rows=rows, mean_bpb_deltas=aggregate,
                     donor_forward_calls=guard.donor_forward_calls, seeds_passed=passes,
                     mean_train_ratio=sum(row["step_time_ratio"] for row in rows) / len(rows),
                     criterion_passes={key: sum(row["criteria"][key] for row in rows)
                                       for key in rows[0]["criteria"]},
                     measured_gate="PASS" if passes >= 4 and eng else "FAIL"))


if __name__ == "__main__":
    main()
