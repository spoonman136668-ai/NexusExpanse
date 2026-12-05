"""Frozen CPU gate for the asymmetric narrow byte stem."""

import argparse
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import random
import re
from statistics import mean
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase65_boundary_compute_gate import measure, step, training_parity
from benchmarks.phase65_corpus import DOMAINS, WEIGHTS, build, windows
from benchmarks.prefix_causality_dev import run, run_boundary
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified

BASE = "a0f2fb221235f51120e4c9f916ca4747a41f2d47"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE71_NARROW_BYTE_STEM_PREREG.md"
MANIFEST = ROOT / "docs/PHASE65_CORPUS_MANIFEST.json"
SEEDS = range(8301, 8306)
DIM, LAYERS, HEADS, CUT, CONTEXT, KV_CONTEXT, STEPS = 128, 16, 4, 4, 48, 256, 64
PROTECTED = ("prose", "code", "instruction")


def corpus():
    fit, check, manifest = build()
    if manifest != json.loads(MANIFEST.read_bytes()):
        raise ValueError("corpus differs from the preregistered manifest")
    domains = {f"{split}/{domain}": windows(raw) for split, data in (("fit", fit), ("check", check))
               for domain, raw in data.items()}
    overlap = {f"{a} vs {b}": len(domains[a] & domains[b]) for a, b in combinations(domains, 2)}
    if any(overlap.values()) or any(len(group["math"]) * 100 > 15 * sum(map(len, group.values()))
                                    for group in (fit, check)):
        raise ValueError("corpus overlap or math-byte cap violation")
    return fit, check, dict(manifest, pairwise_shared_32_byte_windows=overlap)


def batches(seed, fit):
    rng = random.Random(f"phase71-batches:{seed}")
    result = []
    for _ in range(STEPS):
        rows = []
        for domain in DOMAINS:
            raw = fit[domain]
            for _ in range(WEIGHTS[domain] // 5):
                offset = rng.randrange(len(raw) - CONTEXT)
                rows.append(list(raw[offset:offset + CONTEXT + 1]))
        result.append(torch.tensor(rows))
    return result


def init(seed, lower_dim, *, dense=False):
    torch.manual_seed(seed)
    return NexusExpanseByteCore(
        dim=DIM, n_layers=LAYERS, n_heads=HEADS, ffn_mult=2, max_seq_len=KV_CONTEXT,
        dropout=0.0, enable_skip=dense, use_sdpa=True,
        boundary_upper_start=-1 if dense else CUT, lower_dim=lower_dim,
    )


def train(seed, lower_dim, fit_batches, count):
    model = init(seed, lower_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    times = []
    for batch in fit_batches[:count]:
        start = time.perf_counter_ns()
        step(model, optimizer, batch)
        times.append(time.perf_counter_ns() - start)
    return model, times


def updates_under(times, budget):
    elapsed = 0
    for updates, duration in enumerate(times):
        if elapsed + duration > budget:
            return updates, elapsed
        elapsed += duration
    return len(times), elapsed


@torch.inference_mode()
def kv_bytes(control, narrow, check, dense_bytes):
    rows = {}
    for domain, raw in check.items():
        sizes = []
        for model in (control, narrow):
            stream = model.eval().new_kv_cache()
            stream.rebuild(raw[:KV_CONTEXT])
            sizes.append(sum(t.nbytes for pair in stream.kv for t in pair))
        rows[domain] = dict(dense=dense_bytes, arm_a=sizes[0], arm_b=sizes[1],
                            boundary_slots=len(stream.boundary_positions))
    totals = {key: sum(row[key] for row in rows.values()) for key in ("dense", "arm_a", "arm_b")}
    return dict(domains=rows, total_bytes=totals, reduction_vs_arm_a=1 - totals["arm_b"] / totals["arm_a"])


@torch.inference_mode()
def replay(model, directory):
    raw, checks = snapshot_checks(NexusExpanseUnified(model, default_model().reader.counts), snapshot_quant="int8")
    snapshot = directory / "model.pt"
    snapshot.write_bytes(raw)
    cli = json.loads(subprocess.check_output(
        [sys.executable, "-m", "nexus_expanse.cli", "verify", "--snapshot", str(snapshot)], cwd=ROOT,
    ))
    raw = snapshot.read_bytes()
    observed = bytes(range(256)) + "raw UTF-8 é".encode()
    tokens = torch.tensor([list(observed)])
    reference = NexusExpanseUnified.restore(raw)
    full = reference.forward_neural(tokens)[0][0]
    maximum, cursor_exact, prefill_exact, repack_exact = 0.0, True, True, True
    for fast in (False, True):
        active = NexusExpanseUnified.restore(raw, fast_kv_cache=fast)
        repack_exact &= active.snapshot(snapshot_quant="int8") == raw
        for index, byte in enumerate(observed):
            maximum = max(maximum, (full[index] - active.stream.append(byte)).abs().max().item())
        active.reset_context()
        final = active.prefill(observed, adapt=False)
        prefill_exact &= torch.equal(final.patch, full[-1].double().softmax(0))
        cursor = active.snapshot(snapshot_quant="int8")
        resumed = NexusExpanseUnified.restore(cursor, fast_kv_cache=not fast)
        cursor_exact &= resumed.snapshot(snapshot_quant="int8") == cursor
        for byte in b"cursor\x00\xff":
            cursor_exact &= torch.equal(resumed.step(byte, adapt=False).patch, active.step(byte, adapt=False).patch)
    exact = (checks["exact_state"] and cli["status"] == "PASS" and cli["exact_state"]
             and cli["donor_forward_calls"] == 0 and maximum == 0.0 and cursor_exact and prefill_exact and repack_exact)
    return dict(snapshot_sha256=hashlib.sha256(raw).hexdigest(), snapshot_bytes=len(raw), checks=checks,
                cli_verify=cli, cached_max_diff=maximum, prefill_exact=prefill_exact, cursor_exact=cursor_exact,
                int8_repack_exact=repack_exact, passed=exact)


def score(seed, timed, fit_batches, check, dense_bytes):
    budget = min(sum(times) for _, times in timed.values())
    arms, verification = {}, {}
    sizes = kv_bytes(timed[0][0], timed[DIM // 2][0], check, dense_bytes)
    for name, lower in (("arm_a", 0), ("arm_b", DIM // 2)):
        model, times = timed[lower]
        updates, elapsed = updates_under(times, budget)
        steps_score = measure(model, check)
        wall_score = steps_score if updates == STEPS else measure(train(seed, lower, fit_batches, updates)[0], check)
        arms[name] = dict(parameters=sum(p.numel() for p in model.parameters()), step_times_ns=times,
                          step_time_mean_ns=mean(times), equal_steps=steps_score, equal_wall=wall_score,
                          wall_updates=updates, wall_elapsed_ns=elapsed)
        with tempfile.TemporaryDirectory(prefix="phase71-verify-") as directory:
            verification[name] = replay(model, Path(directory))
    a, b = arms["arm_a"], arms["arm_b"]
    deltas = {}
    for mode in ("equal_steps", "equal_wall"):
        deltas[mode] = dict(aggregate=b[mode]["aggregate"] - a[mode]["aggregate"],
                            **{domain: b[mode]["domains"][domain] - a[mode]["domains"][domain]
                               for domain in DOMAINS})
    ratio = b["step_time_mean_ns"] / a["step_time_mean_ns"]
    criteria = dict(speed=ratio <= 0.80, bpb_win=deltas["equal_wall"]["aggregate"] < 0,
                    protected_domains=all(deltas["equal_wall"][name] <= 0 for name in PROTECTED),
                    kv_reduction=sizes["reduction_vs_arm_a"] >= 0.20,
                    exact_replay=all(row["passed"] for row in verification.values()))
    return dict(seed=seed, arms=arms, shared_wall_budget_ns=budget, step_time_ratio=ratio, bpb_deltas=deltas,
                kv=sizes, replay=verification, criteria=criteria)


def flag_off(parent, release, directory):
    compare = """
import sys
from pathlib import Path
import torch
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.unified import NexusExpanseUnified

target, mode, phase71 = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
options = dict(boundary_upper_start=1, boundary_stride_cap=5) if mode == "boundary" else {}
if phase71:
    options["lower_dim"] = 0
torch.set_num_threads(1)
torch.manual_seed(71)
model = NexusExpanseByteCore(
    dim=32, n_layers=2, n_heads=4, ffn_mult=2, max_seq_len=16,
    dropout=0.0, enable_skip=False, **options,
)
runtime = NexusExpanseUnified(model, default_model().reader.counts)
data = torch.arange(16).reshape(1, -1)
target.mkdir()
with torch.inference_mode():
    torch.save(runtime.forward_neural(data)[0], target / "logits.pt")
for quant in ("fp32", "int8"):
    (target / (quant + ".pt")).write_bytes(runtime.snapshot(snapshot_quant=quant))
    if mode == "boundary":
        active = NexusExpanseUnified.restore(runtime.snapshot(snapshot_quant=quant), fast_kv_cache=True)
        active.prefill(bytes(range(24)), adapt=False)
        (target / (quant + "-cursor.pt")).write_bytes(active.snapshot(snapshot_quant=quant))
"""
    outcomes = {}
    for label, reference, mode in (("phase69_dense", parent, "dense"), ("phase69_boundary", parent, "boundary"),
                                   ("v3.15.0_dense", release, "dense")):
        folders = []
        for checkout, phase71 in ((reference, 0), (ROOT, 1)):
            target = directory / f"{label}-{phase71}"
            subprocess.run([sys.executable, "-c", compare, str(target), mode, str(phase71)], cwd=checkout, check=True)
            folders.append(target)
        base, candidate = folders
        outcomes[label] = {path.name: digest(path) == digest(candidate / path.name) for path in sorted(base.iterdir())}
    for label, ref in (("phase69_train", parent), ("v3.15.0_train", release)):
        folder = directory / label
        folder.mkdir()
        outcomes[label] = training_parity(folder, ref)
    return outcomes


def pytest_report(log):
    result = subprocess.run(["pytest", "-q"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.write_bytes(result.stdout)
    summary = result.stdout.decode().strip().splitlines()[-1]
    print(summary, flush=True)
    return dict(command="pytest -q", exit_code=result.returncode, summary=summary, log_sha256=digest(log),
                passed=result.returncode == 0 and bool(re.fullmatch(r"\d+ passed in .+", summary)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "release"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    out, parent, release = args.out.resolve(), args.parent.resolve(), args.release.resolve()
    if (git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(parent, "rev-parse", "HEAD") != BASE or git(release, "rev-parse", "HEAD") != RELEASE
            or any(git(repo, "status", "--porcelain") for repo in (ROOT, parent, release))
            or out.is_relative_to(ROOT) or any(out.with_suffix(ext).exists() for ext in
                                               (".json", ".intent.json", ".pytest.log"))):
        parser.error("use clean frozen checkouts and a new external receipt")
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0")
    binding = dict(frozen_commit=git(ROOT, "rev-parse", "HEAD"), frozen_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   phase69_commit=BASE, release_commit=RELEASE, protocol_sha256=digest(PROTOCOL),
                   runner_sha256=digest(Path(__file__)), corpus_manifest_sha256=digest(MANIFEST))
    fit, check, manifest = corpus()
    atomic(out.with_suffix(".intent.json"), binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, sessions = [], []
    with forbid_donor_forward() as guard:
        # Validate the dense reference geometry before timing either arm.
        dense = init(SEEDS[0], 0, dense=True).eval().new_kv_cache(batched=True)
        dense_bytes = sum(t.nbytes for pair in dense.kv for t in pair)
        del dense
        # Finish all timing before scoring, verification or subprocesses.
        for seed in SEEDS:
            fit_batches = batches(seed, fit)
            order = (0, DIM // 2) if seed % 2 else (DIM // 2, 0)
            for lower in order:
                train(seed, lower, fit_batches, 2)
            timed = {lower: train(seed, lower, fit_batches, STEPS) for lower in order}
            sessions.append((seed, timed, fit_batches))
            print(json.dumps(dict(seed=seed, step_time_ratio=sum(timed[DIM // 2][1]) / sum(timed[0][1]))),
                  flush=True)
        for seed, timed, fit_batches in sessions:
            row = score(seed, timed, fit_batches, check, dense_bytes)
            rows.append(row)
            print(json.dumps(dict(seed=seed, **row["criteria"], equal_wall=row["bpb_deltas"]["equal_wall"])),
                  flush=True)
        prefix = dict(dense=run(), arm_a=run_boundary(), arm_b=run_boundary(lower_dim=16))
    with tempfile.TemporaryDirectory(prefix="phase71-parity-") as directory:
        parity = flag_off(parent, release, Path(directory))
    tests = pytest_report(out.with_suffix(".pytest.log"))
    engineering = (tests["passed"] and all(p["seeds"] == 100 and not p["fails"] and p["max_diff"] == 0.0
                                          for p in prefix.values())
                   and all(all(group.values()) for group in parity.values())
                   and all(row["criteria"]["exact_replay"] for row in rows) and guard.donor_forward_calls == 0)
    summary = dict(speed_seeds=sum(row["criteria"]["speed"] for row in rows),
                   bpb_winning_seeds=sum(row["criteria"]["bpb_win"] and row["criteria"]["protected_domains"]
                                         for row in rows),
                   aggregate_bpb_winning_seeds=sum(row["criteria"]["bpb_win"] for row in rows),
                   kv_reduction_pass=all(row["criteria"]["kv_reduction"] for row in rows),
                   mean_step_time_ratio=mean(row["step_time_ratio"] for row in rows),
                   mean_bpb_deltas={mode: {domain: mean(row["bpb_deltas"][mode][domain] for row in rows)
                                           for domain in ("aggregate", *DOMAINS)}
                                    for mode in ("equal_steps", "equal_wall")})
    scientific = summary["speed_seeds"] >= 4 and summary["bpb_winning_seeds"] >= 4 and summary["kv_reduction_pass"]
    atomic(out, dict(schema="nexus-phase71-narrow-byte-stem-dev-v1", **binding, corpus=manifest,
                     runtime=dict(device="cpu", torch=str(torch.__version__), python=platform.python_version(), threads=1),
                     geometry=dict(dim=DIM, heads=HEADS, layers=LAYERS, cut=CUT, lower_dim=DIM // 2,
                                   lower_heads=HEADS // 2, train_context=CONTEXT, kv_context=KV_CONTEXT, steps=STEPS),
                     rows=rows, summary=summary, prefix=prefix, flag_off=parity, pytest=tests,
                     donor_forward_calls=guard.donor_forward_calls, engineering="PASS" if engineering else "FAIL",
                     scientific="PASS" if scientific else "FAIL",
                     gate="PASS" if engineering and scientific else "FAIL"))


if __name__ == "__main__":
    main()
