"""Frozen CPU development comparison for boundary-selective upper compute."""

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
from benchmarks.phase65_corpus import DOMAINS, WEIGHTS, build
from benchmarks.prefix_causality_dev import run_boundary
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified

BASE = "88057d93abd79131b57b3e089ba1f6683c9300b3"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE65_BOUNDARY_COMPUTE_PREREG.md"
MANIFEST = ROOT / "docs/PHASE65_CORPUS_MANIFEST.json"
SEEDS = range(7701, 7706)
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
        enable_skip=False, use_sdpa=True, boundary_upper_start=2 if enabled else -1,
    )


def step(model, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    logits = model.forward_neural(batch[:, :-1])[0]
    F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1)).backward()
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
def long_context(control, candidate, check):
    """Measure allocated upper KV slots for identical 256-byte held-out prefixes."""
    source = NexusExpanseUnified(control, default_model().reader.counts)
    baseline = source.backbone.new_kv_cache(batched=True)
    first_upper = candidate.boundary_upper_start
    slots = sum(pair[0].shape[1] for pair in baseline.kv[first_upper:])
    del baseline, source
    rows = {}
    for domain, raw in check.items():
        observed = raw[:LONG_CONTEXT]
        active = candidate.new_kv_cache()
        active.rebuild(observed)
        compact_slots = sum(active.upper_slots)
        rows[domain] = dict(raw_bytes=len(observed), boundaries=len(active.boundary_positions),
                            upper_slots_dense=slots, upper_slots_boundary=compact_slots,
                            upper_slot_ratio=compact_slots / slots)
    dense = sum(row["upper_slots_dense"] for row in rows.values())
    compact = sum(row["upper_slots_boundary"] for row in rows.values())
    density = sum(row["boundaries"] for row in rows.values()) / sum(row["raw_bytes"] for row in rows.values())
    return dict(domains=rows, boundary_density=density, upper_slot_ratio=compact / dense,
                upper_byte_span_multiplier=dense / compact)



def cli_parity(work, release, env):
    compare = """
import sys
import torch
from pathlib import Path
from nexus_expanse.cli import default_model
runtime = default_model()
root = Path(sys.argv[1])
tokens = torch.arange(8).reshape(1, -1)
with torch.inference_mode():
    torch.save(runtime.forward_neural(tokens)[0], root / 'logits.pt')
(root / 'fp32.pt').write_bytes(runtime.snapshot())
(root / 'int8.pt').write_bytes(runtime.snapshot(snapshot_quant='int8'))
"""
    paths = [work / name for name in ("release", "phase65")]
    for repo, destination in zip((release, ROOT), paths, strict=True):
        destination.mkdir()
        subprocess.run([sys.executable, "-c", compare, str(destination)], cwd=repo, env=env, check=True)
    result = {name: (paths[0] / name).read_bytes() == (paths[1] / name).read_bytes()
              for name in ("logits.pt", "fp32.pt", "int8.pt")}
    snapshot = paths[0] / "int8.pt"
    result.update(parity(work, release, snapshot))
    rows = []
    for repo, destination in zip((release, ROOT), paths, strict=True):
        ledger = destination / "ledger.jsonl"
        subprocess.run([sys.executable, "-m", "nexus_expanse.cli", "eval-ladder",
                        "--snapshot", str(snapshot), "--tasks-jsonl", str(work / "tasks.jsonl"),
                        "--ledger-jsonl", str(ledger), "--candidates", "4"],
                       cwd=repo, env=env, check=True, stdout=subprocess.DEVNULL)
        row = json.loads(ledger.read_text())
        for name in ("wall_ms", "wall_seconds", "prefill_ms", "ms_per_byte", "bytes_per_second",
                     "git_commit_sha"):
            row.pop(name, None)
        rows.append(json.dumps(row, allow_nan=False).encode())
    result["ledger"] = rows[0] == rows[1]
    return result


def training_parity(work, release):
    fit, heldout = work / "fit.bin", work / "held.bin"
    fit.write_bytes(bytes(range(256)) * 2)
    heldout.write_bytes(bytes(reversed(range(256))))
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    observed = []
    for name, repo in (("base", release), ("candidate", ROOT)):
        run, snapshot = work / name, work / (name + ".pt")
        output = subprocess.check_output([
            sys.executable, "-m", "nexus_expanse.cli", "train", "--device", "cpu",
            "--directory", str(run), "--train-file", str(fit), "--eval-file", str(heldout),
            "--use-sdpa", "--seed", "65", "--dim", "32", "--context", "8", "--layers", "2",
            "--epochs", "1", "--steps-per-epoch", "2", "--batch-per-domain", "2",
            "--eval-blocks", "2", "--snapshot-quant", "int8", "--save-snapshot", str(snapshot),
        ], cwd=repo, env=env, text=True)
        rows = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
        rows[-1].pop("saved_snapshot")
        checkpoints = {path.name: digest(path) for path in run.glob("*.pt")}
        if not checkpoints:
            raise ValueError("flag-off training produced no checkpoints")
        observed.append((rows, checkpoints, digest(snapshot)))
    return dict(zip(("train_cli", "train_checkpoints", "train_int8"),
                    (left == right for left, right in zip(*observed, strict=True)), strict=True))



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
        parameters = sum(parameter.numel() for parameter in model.parameters())
        results.append(dict(parameters=parameters, seconds=sum(times) / 1e9,
                            step_times_ns=times, equal_steps=steps_report, equal_wall=timed_report,
                            wall_updates=updates, wall_elapsed_ns=elapsed))
    baseline, candidate = results
    efficiency = long_context(arms[False][0], arms[True][0], check)
    review = verification(arms[True][0])
    ratio = candidate["seconds"] / baseline["seconds"]
    deltas = {condition: {
        "aggregate": candidate[condition]["aggregate"] - baseline[condition]["aggregate"],
        **{domain: candidate[condition]["domains"][domain] - baseline[condition]["domains"][domain]
           for domain in DOMAINS},
    } for condition in ("equal_steps", "equal_wall")}
    protected = ("prose", "code", "instruction")
    criteria = dict(
        equal_wall=deltas["equal_wall"]["aggregate"] < 0.0,
        protected_domains=all(deltas["equal_wall"][domain] <= 0.0 for domain in protected),
        speed=ratio <= 0.85,
        context_efficiency=efficiency["upper_slot_ratio"] <= 0.40,
        exact_replay=review["cached_max_diff"] == 0.0 and review["int8_exact"],
    )
    return dict(seed=seed, baseline=baseline, boundary=candidate, shared_wall_budget_ns=budget,
                steps=STEPS, step_time_ratio=ratio, bpb_deltas=deltas, verification=review,
                context_efficiency=efficiency,
                criteria=criteria, passed=all(criteria.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    out, release = args.out.resolve(), args.release.resolve()
    if (git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(release, "rev-parse", "HEAD") != RELEASE or git(release, "status", "--porcelain")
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
    with tempfile.TemporaryDirectory(prefix="phase65-") as tmp:
        flag_off = cli_parity(Path(tmp), release, os.environ.copy())
        flag_off.update(training_parity(Path(tmp), release))
    prefix = run_boundary()
    with forbid_donor_forward() as guard:
        rows = []
        for seed in SEEDS:
            row = compare_seed(seed, fit, check)
            rows.append(row)
            print(json.dumps({key: row[key] for key in ("seed", "step_time_ratio", "bpb_deltas", "criteria")}), flush=True)
    passes = sum(row["passed"] for row in rows)
    eng = prefix["max_diff"] == 0.0 and all(flag_off.values()) and guard.donor_forward_calls == 0
    aggregate = {condition: {
        key: sum(row["bpb_deltas"][condition][key] for row in rows) / len(rows)
        for key in ("aggregate", *DOMAINS)
    } for condition in ("equal_steps", "equal_wall")}
    atomic(out, dict(schema="nexus-phase65-boundary-compute-dev-v1", **binding,
                     device="cpu", torch=str(torch.__version__), threads=1, prefix=prefix, flag_off=flag_off,
                     corpus=manifest, rows=rows, mean_bpb_deltas=aggregate,
                     donor_forward_calls=guard.donor_forward_calls, seeds_passed=passes,
                     mean_train_ratio=sum(row["step_time_ratio"] for row in rows) / len(rows),
                     mean_boundary_density=sum(row["context_efficiency"]["boundary_density"] for row in rows) / len(rows),
                     mean_upper_slot_ratio=sum(row["context_efficiency"]["upper_slot_ratio"] for row in rows) / len(rows),
                     measured_gate="PASS" if passes >= 4 and eng else "FAIL"))


if __name__ == "__main__":
    main()
