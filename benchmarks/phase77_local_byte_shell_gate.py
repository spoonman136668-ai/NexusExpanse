"""Frozen parameter-matched Phase 77 CPU development gate."""

import argparse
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
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase65_boundary_compute_gate import measure, step
from benchmarks.phase65_corpus import DOMAINS, windows
from benchmarks.phase71_narrow_byte_stem_gate import batches, corpus, flag_off, replay, updates_under
from benchmarks.prefix_causality_dev import run, run_boundary
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward

BASE = "f2be574d721b4e677d3d2fe2eeaa585c3e0ef032"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE77_LOCAL_BYTE_SHELL_PREREG.md"
MANIFEST = ROOT / "docs/PHASE65_CORPUS_MANIFEST.json"
SEEDS = range(8901, 8906)
STEPS, TRAIN_CONTEXT, CACHE = 64, 48, 220
PARAMETERS = 1_202_513
ARMS = {
    "a": dict(dim=128, lower_dim=96, boundary_upper_start=4),
    "b": dict(dim=120, lower_dim=112, boundary_upper_start=0, local_byte_shell=True, local_conv_kernel=5),
}
EXCLUSIONS = ("eval_ladder_pack.jsonl", "livebench_official.jsonl")
ORIGINAL_FREEZE = "bac874135573222c74812c03c95976f4f476e4bc"


def audit_exclusions(fit, check, paths):
    streams = {f"{split}/{domain}": windows(raw)
               for split, group in (("fit", fit), ("check", check)) for domain, raw in group.items()}
    reports = {}
    for path in paths:
        if path.name not in EXCLUSIONS or path.name in reports:
            raise ValueError("supply each expected exclusion pack at most once")
        excluded = windows(path.read_bytes())
        overlaps = {label: len(group & excluded) for label, group in streams.items()}
        if any(overlaps.values()):
            raise ValueError(f"32-byte window leak against {path.name}")
        reports[path.name] = dict(sha256=digest(path), shared_windows=overlaps)
    return dict(checked=reports, missing=[name for name in EXCLUSIONS if name not in reports])


def model_for(seed, arm):
    torch.manual_seed(seed)
    kwargs = ARMS[arm] if arm != "dense" else dict(dim=128, boundary_upper_start=-1)
    return NexusExpanseByteCore(n_layers=16, n_heads=4, ffn_mult=2, max_seq_len=CACHE, dropout=0.0,
                               enable_skip=arm == "dense", use_sdpa=True, **kwargs)


def train(seed, arm, streams, count):
    model = model_for(seed, arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    times = []
    for batch in streams[:count]:
        start = time.perf_counter_ns()
        step(model, optimizer, batch)
        times.append(time.perf_counter_ns() - start)
    return model, times


@torch.inference_mode()
def cache_sizes(models, check):
    rows = {}
    for domain, raw in check.items():
        sizes = {}
        for arm, model in models.items():
            cache = model.eval().new_kv_cache(batched=True)
            cache.rebuild(raw[:CACHE])
            kv = sum(t.nbytes for pair in cache.kv for t in pair)
            ring = sum(t.nbytes for t in getattr(cache, "local_history", ()))
            carried = getattr(cache, "upper_hidden", None)
            state = kv + ring + (0 if carried is None else carried.nbytes)
            sizes[arm] = dict(attention_kv_bytes=kv, local_history_bytes=ring, cache_bytes=state,
                              allocated_cache_tensor_bytes=cache.tensor_bytes,
                              boundaries=len(cache.boundary_positions) if hasattr(cache, "boundary_positions") else None)
        rows[domain] = sizes
    totals = {arm: sum(row[arm]["cache_bytes"] for row in rows.values()) for arm in models}
    return dict(domains=rows, totals=totals, reduction_vs_a=1 - totals["b"] / totals["a"],
                reduction_vs_dense=1 - totals["b"] / totals["dense"])


def score(seed, timed, streams, check):
    budget = min(sum(times) for _, times in timed.values())
    sizes = cache_sizes({**{key: pair[0] for key, pair in timed.items()}, "dense": model_for(seed, "dense")}, check)
    arms, exact = {}, {}
    for arm, (model, times) in timed.items():
        updates, elapsed = updates_under(times, budget)
        steps = measure(model, check)
        wall = steps if updates == STEPS else measure(train(seed, arm, streams, updates)[0], check)
        arms[arm] = dict(parameters=sum(p.numel() for p in model.parameters()), step_times_ns=times,
                         equal_steps=steps, equal_wall=wall, wall_updates=updates, wall_elapsed_ns=elapsed)
        with tempfile.TemporaryDirectory(prefix="nexus-phase77-replay-") as directory:
            exact[arm] = replay(model, Path(directory))
    a, b = arms["a"], arms["b"]
    deltas = {}
    for mode in ("equal_steps", "equal_wall"):
        deltas[mode] = dict(aggregate=b[mode]["aggregate"] - a[mode]["aggregate"],
                            **{domain: b[mode]["domains"][domain] - a[mode]["domains"][domain]
                               for domain in DOMAINS})
    ratio = sum(b["step_times_ns"]) / sum(a["step_times_ns"])
    result = dict(seed=seed, arms=arms, shared_wall_budget_ns=budget, step_time_ratio=ratio,
                  bpb_deltas=deltas, cache=sizes, replay=exact)
    result["criteria"] = dict(speed=ratio <= 0.75,
                              bpb_win=deltas["equal_wall"]["aggregate"] < 0 and
                              all(deltas["equal_wall"][key] <= 0 for key in ("code", "prose", "instruction")),
                              cache_reduction=sizes["reduction_vs_a"] >= 0.40 and
                              sizes["reduction_vs_dense"] >= 0.75,
                              exact_replay=all(row["passed"] for row in exact.values()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "release"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args()
    out, parent, release = args.out.resolve(), args.parent.resolve(), args.release.resolve()
    log = out.with_suffix(".pytest.log")
    intent = out.with_suffix(".intent.json")
    lineage = git(ROOT, "rev-list", "--first-parent", "--reverse", f"{BASE}..HEAD").splitlines()
    if (not lineage or lineage[0] != ORIGINAL_FREEZE or git(ROOT, "rev-parse", f"{ORIGINAL_FREEZE}^") != BASE
            or git(parent, "rev-parse", "HEAD") != BASE
            or git(release, "rev-parse", "HEAD") != RELEASE
            or any(git(repo, "status", "--porcelain") for repo in (ROOT, parent, release))
            or out.is_relative_to(ROOT) or any(path.exists() for path in (out, log, intent))
            or any(os.environ.get(key) != value for key, value in
                   (("PYTHONHASHSEED", "0"), ("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1")))):
        parser.error("use clean frozen checkouts, single-threaded libraries and a new external receipt")
    fit, check, manifest = corpus()
    exclusions = audit_exclusions(fit, check, args.exclude)
    binding = dict(frozen_commit=git(ROOT, "rev-parse", "HEAD"), frozen_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   phase71_commit=BASE, original_freeze=ORIGINAL_FREEZE, release_commit=RELEASE, protocol_sha256=digest(PROTOCOL),
                   runner_sha256=digest(Path(__file__)), corpus_manifest_sha256=digest(MANIFEST))
    atomic(intent, dict(**binding, exclusions=exclusions))
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sessions = []
    with forbid_donor_forward() as guard:
        # No scoring, CLI subprocesses or test suite compete with timed training.
        for seed in SEEDS:
            streams = batches(seed, fit)
            if len(streams) != STEPS or streams[0].shape[1] != TRAIN_CONTEXT + 1:
                raise ValueError("training fixture geometry drift")
            order = ("a", "b") if seed % 2 else ("b", "a")
            for arm in order:
                warm, _ = train(seed, arm, streams, 2)
                if sum(p.numel() for p in warm.parameters()) != PARAMETERS:
                    raise ValueError("arms must match the frozen parameter count exactly")
            timed = {arm: train(seed, arm, streams, STEPS) for arm in order}
            sessions.append((seed, timed, streams))
            ratio = sum(timed["b"][1]) / sum(timed["a"][1])
            print(json.dumps(dict(seed=seed, step_time_ratio=ratio)), flush=True)

        with log.open("xb") as stream, subprocess.Popen(["pytest", "-q"], cwd=ROOT, stdout=stream,
                                                       stderr=subprocess.STDOUT) as pytest:
            rows = []
            for seed, timed, streams in sessions:
                row = score(seed, timed, streams, check)
                rows.append(row)
                print(json.dumps(dict(seed=seed, criteria=row["criteria"],
                                      equal_wall=row["bpb_deltas"]["equal_wall"])), flush=True)
            prefix = dict(dense=run(), boundary=run_boundary(), narrow=run_boundary(16, 2),
                          shell=run_boundary(16, local_byte_shell=True))
            with tempfile.TemporaryDirectory(prefix="nexus-phase77-flag-off-") as directory:
                parity = flag_off(parent, release, Path(directory))
            print("Development scoring and exact replay checks finished. Waiting for pytest.", flush=True)
            code = pytest.wait()
    output = log.read_text()
    summary = dict(speed_seeds=sum(row["criteria"]["speed"] for row in rows),
                   bpb_winning_seeds=sum(row["criteria"]["bpb_win"] for row in rows),
                   cache_passing_seeds=sum(row["criteria"]["cache_reduction"] for row in rows),
                   mean_step_time_ratio=mean(row["step_time_ratio"] for row in rows),
                   mean_cache_reduction_vs_a=mean(row["cache"]["reduction_vs_a"] for row in rows),
                   mean_cache_reduction_vs_dense=mean(row["cache"]["reduction_vs_dense"] for row in rows),
                   mean_bpb_deltas={mode: {domain: mean(row["bpb_deltas"][mode][domain] for row in rows)
                                           for domain in ("aggregate", *DOMAINS)}
                                    for mode in ("equal_steps", "equal_wall")})
    last_line = output.strip().splitlines()[-1]
    pytest_ok = code == 0 and re.fullmatch(r"\d+ passed in .+", last_line) and "warnings summary" not in output
    engineering = (pytest_ok and all(row["seeds"] == 100 and not row["fails"] and row["max_diff"] == 0.0
                                     for row in prefix.values())
                   and all(all(group.values()) for group in parity.values())
                   and all(row["criteria"]["exact_replay"] for row in rows)
                   and guard.donor_forward_calls == 0)
    science = summary["speed_seeds"] >= 4 and summary["bpb_winning_seeds"] >= 4 and summary["cache_passing_seeds"] == 5
    verdicts = dict(engineering="PASS" if engineering else "FAIL",
                    cpu_gate="PASS" if engineering and science else "FAIL",
                    scientific="UNVERIFIED", deployment="UNVERIFIED")
    atomic(out, dict(schema="nexus-phase77-local-byte-shell-dev-v1", **binding, corpus=manifest,
                     external_exclusions=exclusions, geometry=dict(arms=ARMS, context=CACHE, steps=STEPS,
                                                                 train_context=TRAIN_CONTEXT, parameters=PARAMETERS),
                     runtime=dict(device="cpu", torch=torch.__version__, platform=platform.platform(),
                                  python=platform.python_version(), threads=1, elapsed_seconds=time.perf_counter() - started),
                     rows=rows, summary=summary, prefix=prefix, flag_off=parity,
                     pytest=dict(command="pytest -q", exit_code=code, summary=last_line, sha256=digest(log)),
                     donor_forward_calls=guard.donor_forward_calls, **verdicts))
    print(json.dumps(dict(**verdicts, **summary)), flush=True)


if __name__ == "__main__":
    main()
