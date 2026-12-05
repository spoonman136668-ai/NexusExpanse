"""Frozen five-seed CPU comparison of next-byte prediction and Soft-MTP."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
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
from benchmarks.gate17_gpu_scaling_harness import loss_for
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase65_boundary_compute_gate import measure
from benchmarks.phase65_corpus import DOMAINS
from benchmarks.phase71_narrow_byte_stem_gate import batches, corpus, flag_off, replay, updates_under
from benchmarks.prefix_causality_dev import run, run_boundary
from nexus_expanse.cli import continuation
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.soft_mtp import speculative_continuation
from nexus_expanse.unified import NexusExpanseUnified

BASE = "f2be574d721b4e677d3d2fe2eeaa585c3e0ef032"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PARENT_RECEIPT = ROOT / "evidence/phase71-narrow-byte-stem-dev-001.json"
PROTOCOL = ROOT / "docs/PHASE73_SOFT_MTP_PREREG.md"
MANIFEST = ROOT / "docs/PHASE65_CORPUS_MANIFEST.json"
SEEDS = range(8501, 8506)
WIDTH, LOWER, LAYERS, HEADS, CUT, CONTEXT = 64, 48, 4, 4, 1, 128
HORIZONS = (1, 3)
PROTECTED = ("prose", "code", "instruction")
DEVICE = torch.device("cpu")


def init(seed, horizon):
    torch.manual_seed(seed)
    return NexusExpanseByteCore(
        dim=WIDTH, lower_dim=LOWER, n_layers=LAYERS, n_heads=HEADS, max_seq_len=CONTEXT,
        boundary_upper_start=CUT, ffn_mult=2, enable_skip=False, dropout=0.0, use_sdpa=True,
        soft_mtp_horizon=horizon,
    )


def train(seed, horizon, prepared_batches, count):
    model = init(seed, horizon)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    times = []
    for batch, keep in prepared_batches[:count]:
        start = time.perf_counter_ns()
        optimizer.zero_grad(set_to_none=True)
        loss_for(model, batch, keep, "fp32", DEVICE).backward()
        optimizer.step()
        times.append(time.perf_counter_ns() - start)
    return model, times


def choose(probabilities, _output):
    return int(probabilities.argmax())


def spec_check(raw, check):
    rows = []
    for fast in (False, True):
        for domain, stream in check.items():
            prompt, length = stream[:CONTEXT + 11], 41
            legacy, speculative = (NexusExpanseUnified.restore(raw, fast_decode=True, fast_kv_cache=fast)
                                   for _ in range(2))
            legacy.no_episodic = speculative.no_episodic = True
            expected = continuation(legacy, legacy.prefill(prompt, adapt=False), length)
            result, report = speculative_continuation(
                speculative, speculative.prefill(prompt, adapt=False), length, choose,
            )
            diff = max((legacy._previous[0] - speculative._previous[0]).abs()).item()
            cursor_exact = legacy.snapshot(snapshot_quant="int8") == speculative.snapshot(snapshot_quant="int8")
            rows.append(dict(domain=domain, fast_kv_cache=fast, prompt_sha256=hashlib.sha256(prompt).hexdigest(),
                             expected_hex=expected.hex(), speculative_hex=result.hex(), exact=result == expected,
                             final_probability_diff=diff, exact_cursor=cursor_exact, **report))
    accepted = sum(row["accepted_bytes"] for row in rows)
    blocks = sum(row["verification_blocks"] for row in rows)
    return dict(rows=rows, accepted_bytes=accepted, verification_blocks=blocks,
                mean_accepted_bytes_per_forward=accepted / blocks,
                exact=all(row["exact"] and row["exact_cursor"] and row["final_probability_diff"] == 0.0
                          for row in rows))


def score_seed(seed, arms, prepared_batches, check, work):
    budget = min(sum(times) for _, times in arms.values())
    scores, exports = {}, {}
    for name, horizon in zip(("arm_a", "arm_b"), HORIZONS, strict=True):
        model, times = arms[horizon]
        updates, elapsed = updates_under(times, budget)
        bpb = measure(model, check)
        wall = bpb if updates == len(times) else measure(train(seed, horizon, prepared_batches, updates)[0], check)
        scores[name] = dict(parameters=sum(p.numel() for p in model.parameters()), step_times_ns=times,
                            mean_step_ns=mean(times), equal_steps=bpb, equal_wall=wall,
                            wall_updates=updates, wall_elapsed_ns=elapsed)
        path = work / name
        path.mkdir()
        exports[name] = replay(model, path)
    a, b = (scores[name] for name in ("arm_a", "arm_b"))
    spec = spec_check((work / "arm_b/model.pt").read_bytes(), check)
    comparisons = {}
    for condition in ("equal_steps", "equal_wall"):
        deltas = {domain: b[condition]["domains"][domain] - a[condition]["domains"][domain] for domain in DOMAINS}
        delta = b[condition]["aggregate"] - a[condition]["aggregate"]
        protected = all(deltas[name] <= 0 for name in PROTECTED)
        comparisons[condition] = dict(aggregate_delta=delta, domain_deltas=deltas, protected=protected,
                                      passed=delta < 0 and protected)
    ratio = b["mean_step_ns"] / a["mean_step_ns"]
    return dict(seed=seed, arms=scores, wall_budget_ns=budget, comparison=comparisons, ratio=ratio,
                overhead_pass=ratio <= 1.10, added_parameters=b["parameters"] - a["parameters"],
                snapshots=exports, speculative=spec)


def narrow_flag_off(parent, directory):
    compare = """
import sys
from pathlib import Path
import torch
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.unified import NexusExpanseUnified

folder, active = Path(sys.argv[1]), int(sys.argv[2])
opts = {"soft_mtp_horizon": 1} if active else {}
torch.manual_seed(73)
torch.set_num_threads(1)
model = NexusExpanseByteCore(dim=64, lower_dim=48, n_layers=4, ffn_mult=2, n_heads=4,
                            enable_skip=False, dropout=0.0, boundary_upper_start=1, max_seq_len=16, **opts)
runtime = NexusExpanseUnified(model, default_model().reader.counts)
data = bytes(range(32))
with torch.inference_mode():
    torch.save(runtime.forward_neural(torch.tensor([list(data)]))[0], folder / "logits.pt")
for quant in ("fp32", "int8"):
    raw = runtime.snapshot(snapshot_quant=quant)
    (folder / (quant + ".pt")).write_bytes(raw)
    restored = NexusExpanseUnified.restore(raw, fast_kv_cache=True)
    restored.prefill(data)
    (folder / (quant + "-cursor.pt")).write_bytes(restored.snapshot(snapshot_quant=quant))
"""
    dirs = [directory / name for name in ("source", "current")]
    for active, (checkout, folder) in enumerate(zip((parent, ROOT), dirs, strict=True)):
        folder.mkdir()
        subprocess.run([sys.executable, "-c", compare, str(folder), str(active)], cwd=checkout, check=True)
    return {path.name: digest(path) == digest(dirs[1] / path.name) for path in sorted(dirs[0].iterdir())}


def check_engineering(tests, prefix, legacy, rows, donor_calls):
    return (tests["passed"] and not donor_calls
            and all(p["seeds"] == 100 and p["max_diff"] == 0.0 and not p["fails"] for p in prefix.values())
            and all(all(group.values()) for group in legacy.values())
            and all(row["speculative"]["exact"] and all(snap["passed"] for snap in row["snapshots"].values())
                    for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "release"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    out, parent, release = (path.resolve() for path in (args.out, args.parent, args.release))
    intent, artifacts, test_log = (out.with_suffix(s) for s in (".intent.json", ".artifacts", ".pytest.log"))
    if (git(ROOT, "rev-parse", "HEAD^") != BASE or git(parent, "rev-parse", "HEAD") != BASE
            or git(release, "rev-parse", "HEAD") != RELEASE
            or any(git(path, "status", "--porcelain") for path in (ROOT, parent, release))
            or any(path.exists() for path in (out, intent, artifacts, test_log))
            or out.is_relative_to(ROOT) or os.environ.get("PYTHONHASHSEED") != "0"):
        parser.error("use a clean frozen direct child, clean comparison checkouts and a new external receipt")
    fit, check, manifest = corpus()
    binding = dict(frozen_commit=git(ROOT, "rev-parse", "HEAD"), frozen_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   phase71_commit=BASE, release_commit=RELEASE, phase71_receipt_sha256=digest(PARENT_RECEIPT),
                   protocol_sha256=digest(PROTOCOL), runner_sha256=digest(Path(__file__)),
                   corpus_manifest_sha256=digest(MANIFEST))
    atomic(intent, dict(binding, corpus=manifest))
    artifacts.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prepared, rows = [], []
    with forbid_donor_forward() as guard:
        for seed in SEEDS:
            fit_batches = [(batch, torch.ones_like(batch[:, 1:], dtype=torch.bool)) for batch in batches(seed, fit)]
            order = HORIZONS if seed % 2 else HORIZONS[::-1]
            for horizon in order:
                train(seed, horizon, fit_batches, 2)
            arms = {horizon: train(seed, horizon, fit_batches, len(fit_batches)) for horizon in order}
            prepared.append((seed, arms, fit_batches))
            print(json.dumps(dict(seed=seed, step_ratio=sum(arms[3][1]) / sum(arms[1][1]))), flush=True)

        with test_log.open("xb") as log, subprocess.Popen(
            ["pytest", "-q"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
        ) as suite:
            for seed, arms, fit_batches in prepared:
                work = artifacts / str(seed)
                work.mkdir()
                row = score_seed(seed, arms, fit_batches, check, work)
                rows.append(row)
                print(json.dumps(dict(seed=seed, comparisons=row["comparison"],
                                      speculative_exact=row["speculative"]["exact"],
                                      accepted=row["speculative"]["mean_accepted_bytes_per_forward"])), flush=True)
            prefix = dict(dense=run(), arm_a=run_boundary(lower_dim=24),
                          arm_b=run_boundary(lower_dim=24, soft_mtp_horizon=3))
            with tempfile.TemporaryDirectory(prefix="phase73-flag-off-") as temp:
                legacy = flag_off(parent, release, Path(temp))
                legacy["phase71_narrow"] = narrow_flag_off(parent, Path(temp))
            pytest_exit = suite.wait()
    pytest_summary = test_log.read_text().strip().splitlines()[-1]
    tests = dict(command="pytest -q", exit_code=pytest_exit, summary=pytest_summary, log_sha256=digest(test_log),
                 passed=pytest_exit == 0 and bool(re.fullmatch(r"\d+ passed in .+", pytest_summary)))
    counts = {condition: sum(row["comparison"][condition]["passed"] for row in rows)
              for condition in ("equal_steps", "equal_wall")}
    means = {condition: dict(aggregate=mean(row["comparison"][condition]["aggregate_delta"] for row in rows),
                             **{domain: mean(row["comparison"][condition]["domain_deltas"][domain] for row in rows)
                                for domain in DOMAINS})
             for condition in counts}
    accepted = sum(row["speculative"]["accepted_bytes"] for row in rows)
    blocks = sum(row["speculative"]["verification_blocks"] for row in rows)
    speed = sum(row["overhead_pass"] for row in rows)
    engineering = check_engineering(tests, prefix, legacy, rows, guard.donor_forward_calls)
    scientific = (all(n >= 4 for n in counts.values()) and speed >= 4 and accepted / blocks > 1.0
                  and all(row["speculative"]["exact"] for row in rows))
    atomic(out, dict(schema="nexus-phase73-soft-mtp-dev-v1", **binding, corpus=manifest,
                     runtime=dict(device="cpu", torch=str(torch.__version__), python=platform.python_version(),
                                  threads=1), geometry=dict(dim=WIDTH, lower_dim=LOWER, layers=LAYERS,
                                                           boundary_upper_start=CUT, context=CONTEXT),
                     rows=rows, summary=dict(qualified_bpb_seeds=counts, mean_bpb_deltas=means,
                                             overhead_seeds=speed, mean_step_ratio=mean(row["ratio"] for row in rows),
                                             speculative_cases=sum(len(row["speculative"]["rows"]) for row in rows),
                                             speculative_exact=sum(case["exact"] for row in rows
                                                                   for case in row["speculative"]["rows"]),
                                             speculative_accepted_bytes=accepted, speculative_forward_blocks=blocks,
                                             mean_accepted_bytes_per_forward=accepted / blocks,
                                             parameters_at_width_768_horizon_3=2 * 768 * 16 * (3 - 1)),
                     prefix=prefix, flag_off=legacy, pytest=tests, donor_forward_calls=guard.donor_forward_calls,
                     engineering="PASS" if engineering else "FAIL", scientific="PASS" if scientific else "FAIL",
                     gate="PASS" if engineering and scientific else "FAIL"))
    print(pytest_summary)


if __name__ == "__main__":
    main()
