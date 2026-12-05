"""Frozen CPU development gate for upper value residuals and Goldilocks."""

import argparse
from collections import Counter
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
from torch.nn import functional as F

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase65_boundary_compute_gate import measure
from benchmarks.phase65_corpus import DOMAINS, WEIGHTS
from benchmarks.phase71_narrow_byte_stem_gate import corpus, flag_off, replay, updates_under
from benchmarks.prefix_causality_dev import run, run_boundary
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.goldilocks import Goldilocks

BASE = "f2be574d721b4e677d3d2fe2eeaa585c3e0ef032"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE74_VRES_AND_GOLDILOCKS_PREREG.md"
MANIFEST = ROOT / "docs/PHASE65_CORPUS_MANIFEST.json"
SEEDS = range(8601, 8606)
ARMS = ("arm_a", "arm_b", "arm_c")
PAIRS = (("arm_b", "arm_a"), ("arm_c", "arm_a"), ("arm_c", "arm_b"))
WIDTH, LOWER, LAYERS, HEADS, CUT, CONTEXT, BLOCK, STEPS = 64, 48, 4, 4, 1, 128, 48, 64
GROUPS = tuple(WEIGHTS[d] // 5 for d in DOMAINS)
POLICY = Goldilocks(2)


def batches(seed, fit):
    rng = random.Random(f"phase74-byte-blocks:{seed}")
    result = []
    for _ in range(STEPS):
        pool, control = [], []
        for domain, blocks in zip(DOMAINS, GROUPS, strict=True):
            raw = fit[domain]
            control.extend(range(len(pool), len(pool) + blocks))
            for _ in range(blocks * POLICY.pool_mult):
                index = rng.randrange(len(raw) - BLOCK)
                pool.append(list(raw[index:index + BLOCK + 1]))
        candidates = torch.tensor(pool)
        result.append((candidates[control], candidates, torch.ones_like(candidates[:, 1:], dtype=torch.bool)))
    return result


def init(seed, arm):
    torch.manual_seed(seed)
    return NexusExpanseByteCore(
        dim=WIDTH, lower_dim=LOWER, n_layers=LAYERS, n_heads=HEADS, max_seq_len=CONTEXT,
        boundary_upper_start=CUT, ffn_mult=2, dropout=0.0, enable_skip=False, use_sdpa=True,
        upper_value_residual=arm != "arm_a",
    )


def train(seed, arm, fit_batches, count):
    model = init(seed, arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    times = []
    for batch, candidates, keep in fit_batches[:count]:
        start = time.perf_counter_ns()
        if arm == "arm_c":
            scores = POLICY.score(model, candidates, keep)
            selected = POLICY.select(scores, GROUPS)
            batch = candidates.index_select(0, selected)
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_neural(batch[:, :-1])[0]
        F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1)).backward()
        optimizer.step()
        times.append(time.perf_counter_ns() - start)
    return model, times


@torch.inference_mode()
def cache_sizes(model, check):
    rows = {}
    for name, raw in check.items():
        cache = model.new_kv_cache(fast_kv_cache=True)
        cache.rebuild(raw[:CONTEXT + 17])
        sizes = [sum(t.nbytes for t in pair) for pair in cache.kv]
        rows[name] = dict(layer_kv_bytes=sizes, kv_bytes=sum(sizes), cache_bytes=cache.tensor_bytes,
                          boundaries=len(cache.boundary_positions))
    return rows


def delta(candidate, control):
    values = {d: candidate["domains"][d] - control["domains"][d] for d in DOMAINS}
    aggregate = candidate["aggregate"] - control["aggregate"]
    protected = all(values[name] <= 0 for name in ("prose", "code", "instruction"))
    return dict(aggregate=aggregate, domains=values, protected=protected, passed=aggregate < 0 and protected)


def score_seed(seed, arms, fit_batches, check, work):
    reports = {}
    for arm, (model, times) in arms.items():
        start = model.v_res_logit
        reports[arm] = dict(parameters=sum(p.numel() for p in model.parameters()), step_times_ns=times,
                            mean_step_ns=mean(times), equal_steps=measure(model, check),
                            value_residual_alpha=[] if start is None else start.detach().sigmoid().tolist(),
                            kv=cache_sizes(model, check))
    scores = {(arm, STEPS): report["equal_steps"] for arm, report in reports.items()}
    comparisons = {}
    for candidate, control in PAIRS:
        budget = min(sum(arms[name][1]) for name in (candidate, control))
        wall = {}
        for name in (candidate, control):
            updates, elapsed = updates_under(arms[name][1], budget)
            if (name, updates) not in scores:
                scores[name, updates] = measure(train(seed, name, fit_batches, updates)[0], check)
            wall[name] = dict(bpb=scores[name, updates], updates=updates, elapsed_ns=elapsed)
        steps = delta(reports[candidate]["equal_steps"], reports[control]["equal_steps"])
        timed = delta(wall[candidate]["bpb"], wall[control]["bpb"])
        ratio = reports[candidate]["mean_step_ns"] / reports[control]["mean_step_ns"]
        comparisons[f"{candidate}_vs_{control}"] = dict(equal_steps=steps, equal_wall=timed, wall=wall,
                                                         budget_ns=budget, step_ratio=ratio)
    zero_extra_kv = reports["arm_a"]["kv"] == reports["arm_b"]["kv"] == reports["arm_c"]["kv"]
    main = comparisons["arm_b_vs_arm_a"]
    conditions = dict(equal_steps=main["equal_steps"]["passed"], equal_wall=main["equal_wall"]["passed"],
                      speed=main["step_ratio"] <= 1.03, zero_extra_kv=zero_extra_kv)
    for name, (model, _) in arms.items():
        directory = work / name
        directory.mkdir()
        reports[name]["snapshot"] = replay(model, directory)
    return dict(seed=seed, arms=reports, comparisons=comparisons, arm_b_criteria=conditions,
                arm_b_qualified=all(conditions.values()))


def parity(parent, release, temp):
    inherited = flag_off(parent, release, temp)
    result = {name.replace("phase69_", "phase71_"): checks for name, checks in inherited.items()}
    compare = """
import sys
from pathlib import Path
import torch
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.unified import NexusExpanseUnified

folder, active = Path(sys.argv[1]), int(sys.argv[2])
torch.manual_seed(74)
torch.set_num_threads(1)
options = {"upper_value_residual": False} if active else {}
model = NexusExpanseByteCore(dim=32, lower_dim=24, n_layers=4, ffn_mult=2, max_seq_len=16,
                            boundary_upper_start=1, dropout=0, **options)
runtime = NexusExpanseUnified(model, default_model().reader.counts)
raw = bytes(range(32))
with torch.inference_mode():
    torch.save(runtime.forward_neural(torch.tensor([list(raw)]))[0], folder / "logits.pt")
for quant in ("fp32", "int8"):
    encoded = runtime.snapshot(snapshot_quant=quant)
    (folder / (quant + ".pt")).write_bytes(encoded)
    resumed = NexusExpanseUnified.restore(encoded, fast_kv_cache=True)
    resumed.prefill(raw, adapt=False)
    (folder / (quant + "-cursor.pt")).write_bytes(resumed.snapshot(snapshot_quant=quant))
"""
    paths = [temp / name for name in ("narrow-parent", "narrow-current")]
    for active, (checkout, folder) in enumerate(zip((parent, ROOT), paths, strict=True)):
        folder.mkdir()
        subprocess.run([sys.executable, "-c", compare, str(folder), str(active)], cwd=checkout, check=True)
    result["phase71_narrow"] = {path.name: digest(path) == digest(paths[1] / path.name)
                                for path in sorted(paths[0].iterdir())}
    return result


def summarize(rows):
    passes = Counter(key for row in rows for key, passed in row["arm_b_criteria"].items() if passed)
    comparisons = {}
    for candidate, control in PAIRS:
        name = f"{candidate}_vs_{control}"
        pair = [row["comparisons"][name] for row in rows]
        comparisons[name] = {condition: dict(
            winning_seeds=sum(r[condition]["aggregate"] < 0 for r in pair),
            protected_winning_seeds=sum(r[condition]["passed"] for r in pair),
            mean_aggregate_delta=mean(r[condition]["aggregate"] for r in pair),
            mean_domain_deltas={domain: mean(r[condition]["domains"][domain] for r in pair)
                                for domain in DOMAINS},
        ) for condition in ("equal_steps", "equal_wall")}
        comparisons[name]["mean_step_ratio"] = mean(r["step_ratio"] for r in pair)
    return dict(arm_b_qualified_seeds=sum(row["arm_b_qualified"] for row in rows),
                arm_b_criteria_counts={name: passes[name] for name in rows[0]["arm_b_criteria"]},
                comparisons=comparisons)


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
                   phase71_commit=BASE, release_commit=RELEASE, protocol_sha256=digest(PROTOCOL),
                   runner_sha256=digest(Path(__file__)), corpus_manifest_sha256=digest(MANIFEST))
    atomic(intent, dict(binding, corpus=manifest))
    artifacts.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    timed, rows = [], []
    with forbid_donor_forward() as guard:
        for index, seed in enumerate(SEEDS):
            raw_batches = batches(seed, fit)
            shift = index % len(ARMS)
            order = ARMS[shift:] + ARMS[:shift]
            for arm in order:
                train(seed, arm, raw_batches, 2)
            arms = {arm: train(seed, arm, raw_batches, STEPS) for arm in order}
            timed.append((seed, arms, raw_batches))
            times = {arm: mean(arms[arm][1]) / mean(arms["arm_a"][1]) for arm in ARMS}
            print(json.dumps(dict(seed=seed, step_ratios=times)), flush=True)
        with test_log.open("xb") as log, subprocess.Popen(
            ["pytest", "-q"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
        ) as suite:
            for seed, arms, fit_batches in timed:
                directory = artifacts / str(seed)
                directory.mkdir()
                row = score_seed(seed, arms, fit_batches, check, directory)
                rows.append(row)
                print(json.dumps(dict(seed=seed, arm_b=row["arm_b_criteria"],
                                      deltas={name: (r["equal_steps"]["aggregate"], r["equal_wall"]["aggregate"])
                                              for name, r in row["comparisons"].items()})), flush=True)
            prefix = dict(dense=run(), arm_a=run_boundary(lower_dim=24, n_layers=4),
                          value_residual=run_boundary(lower_dim=24, upper_value_residual=True, n_layers=4))
            with tempfile.TemporaryDirectory(prefix="phase74-flag-off-") as temp:
                legacy = parity(parent, release, Path(temp))
            pytest_exit = suite.wait()

    pytest_summary = test_log.read_text().strip().splitlines()[-1]
    tests = dict(command="pytest -q", exit_code=pytest_exit, summary=pytest_summary, log_sha256=digest(test_log),
                 passed=pytest_exit == 0 and bool(re.fullmatch(r"\d+ passed in .+", pytest_summary)))
    summary = summarize(rows)
    engineering = (tests["passed"] and guard.donor_forward_calls == 0
                   and all(r["seeds"] == 100 and r["max_diff"] == 0.0 and not r["fails"] for r in prefix.values())
                   and all(all(checks.values()) for checks in legacy.values())
                   and all(row["arm_b_criteria"]["zero_extra_kv"]
                           and all(arm["snapshot"]["passed"] for arm in row["arms"].values()) for row in rows))
    scientific = summary["arm_b_qualified_seeds"] >= 4
    atomic(out, dict(schema="nexus-phase74-vres-and-goldilocks-dev-v1", **binding, corpus=manifest,
                     runtime=dict(device="cpu", torch=str(torch.__version__), python=platform.python_version(),
                                  threads=1), geometry=dict(dim=WIDTH, lower_dim=LOWER, layers=LAYERS, heads=HEADS,
                                                           boundary_upper_start=CUT, context=CONTEXT, block=BLOCK),
                     goldilocks=dict(pool_mult=POLICY.pool_mult, low_pct=POLICY.low_pct, high_pct=POLICY.high_pct,
                                     gradient_blocks=dict(zip(DOMAINS, GROUPS, strict=True)),
                                     gradient_math_byte_share=GROUPS[-1] / sum(GROUPS)),
                     rows=rows, summary=summary, prefix=prefix, flag_off=legacy, pytest=tests,
                     donor_forward_calls=guard.donor_forward_calls, engineering="PASS" if engineering else "FAIL",
                     scientific="PASS" if scientific else "FAIL", gate="PASS" if engineering and scientific else "FAIL"))
    print(pytest_summary)


if __name__ == "__main__":
    main()
