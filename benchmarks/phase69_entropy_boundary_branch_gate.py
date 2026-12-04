"""Frozen CPU verification of shared-prefix entropy branching."""

import argparse
import hashlib
import json
import math
import os
from statistics import mean
import subprocess
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase65_boundary_compute_gate import cli_parity, training_parity
from benchmarks.prefix_causality_dev import run, run_boundary
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import Verification, VerifiedByteSearch, ungraded_candidate

BASE = "54c243dfbffe9a9f3efff72e38706d9640ffb7b0"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE69_ENTROPY_BOUNDARY_BRANCH_PREREG.md"
SEEDS = range(8101, 8106)
PREFIX = b"Answer: "
LABELS = b"ABCDEFGH"
STOP = b"\n"
LENGTH = len(PREFIX) + 2
CASES = (
    ("prose", b"Which is a bird? A tern B trout:", b"A"),
    ("prose", b"Where is ice? A stove B freezer:", b"B"),
    ("prose", b"Ocean is a kind of A water B rock:", b"A"),
    ("prose", b"Which is dry? A lake B dune:", b"B"),
    ("code", b"Python index starts at A 1 B 0:", b"B"),
    ("code", b"JS const is A binding B loop:", b"A"),
    ("code", b"Returns x in Rust? A x B break:", b"A"),
    ("instruction", b"Choose the last word. A blue B ink:", b"B"),
    ("instruction", b"Return lowercase. A sun B SUN:", b"A"),
    ("math", b"2 + 3 equals A 4 B 5:", b"B"),
)


def tasks():
    return [(domain, prompt.rjust(48, b" "), answer) for domain, prompt, answer in CASES]


def tiny_model(boundary, *, scripted):
    torch.manual_seed(69)
    core = NexusExpanseByteCore(
        dim=32, n_layers=2, ffn_mult=2, max_seq_len=64, dropout=0.0, untied_readout=True,
        ffn_kind="dense", boundary_upper_start=1 if boundary else -1,
    )
    if scripted:
        with torch.no_grad():
            for parameter in core.parameters():
                parameter.zero_()
            core.out_norm.weight.fill_(1)
            # Produce a predictable wrapper followed by a genuinely ambiguous
            # label position. The model encodes no per-task reference answer.
            for index, possible in enumerate([bytes((byte,)) for byte in PREFIX] + [LABELS, STOP]):
                core.pos_emb.weight[47 + index, index] = 1
                core.readout.weight[list(possible), index] = 4
            core.readout.weight.sub_(core.readout.weight.mean(1, keepdim=True))
    counts = CompactBigram.from_dense(np.zeros((256, 256), dtype="<u4"))
    return NexusExpanseUnified(core, counts)


def engine(raw, *, branch=False, fast=False):
    return VerifiedByteSearch(raw, always_wake=True, no_episodic=True, entropy_branching=branch,
                              fast_kv_cache=fast)


def grader(answer):
    def verify(raw):
        passed = raw.rstrip(b"\n") == PREFIX + answer
        return Verification(passed, int(passed), 1, None)
    return verify


def check_profile(raw):
    trace = engine(raw).forecast_trace(tasks()[0][1], PREFIX)
    p = -torch.special.xlogy(trace, trace).sum(-1) / math.log(2)
    assert p.shape[0] == len(PREFIX) + 1 and bool((p[:-1] < 1).all()) and p[-1] >= 1
    assert bytes(trace[:-1].argmax(-1).tolist()) == PREFIX
    return p.tolist()


def score(raw, seed, branch):
    search = engine(raw, branch=branch)
    start = time.perf_counter()
    results = [
        search.run(prompt, grader(answer), candidates=8, max_bytes=LENGTH, seed=seed + 64 * index)
        for index, (_, prompt, answer) in enumerate(tasks())
    ]
    elapsed = time.perf_counter() - start
    return results, elapsed


def compare(raw, seed):
    order = (False, True) if seed % 2 else (True, False)
    arms = {enabled: score(raw, seed, enabled) for enabled in order}
    control, t0 = arms[False]
    active, t1 = arms[True]
    greedy = engine(raw)
    parity_checks = []
    records = []
    for index, ((domain, prompt, answer), a, b) in enumerate(zip(tasks(), control, active, strict=True)):
        single = greedy.run(prompt, grader(answer), candidates=1, max_bytes=LENGTH).selected
        parity_checks.append((b.candidates[0].raw, b.candidates[0].logprob) == (single.raw, single.logprob))
        records.append(dict(id=index, domain=domain, baseline_correct=a.selected.verification.passed,
                            branching_correct=b.selected.verification.passed, exact_greedy=parity_checks[-1],
                            dense_decoded_bytes=a.decoded_byte_count, branch_decoded_bytes=b.decoded_byte_count,
                            fork=b.branching))
    saves = sum(res.decoded_byte_count for res in active) / sum(res.decoded_byte_count for res in control)
    accuracy = (sum(r.selected.verification.passed for r in active)
                - sum(r.selected.verification.passed for r in control)) / len(tasks())
    assert all(r.donor_forward_calls == 0 for r in (*control, *active))
    return dict(decoded_byte_ratio=saves, wall_clock_ratio=t1 / t0, accuracy_delta=accuracy,
                baseline_wall_s=t0, branching_wall_s=t1, greedy_exact=sum(parity_checks),
                task_count=len(tasks()), tasks=records)


def branch_prefix():
    failures = []
    maximum = 0.
    fixtures = [tiny_model(boundary, scripted=False).snapshot(snapshot_quant="int8")
                for boundary in (False, True)]
    for index in range(100):
        raw = fixtures[index % 2]
        control = engine(raw, fast=index % 4 >= 2)
        active = engine(raw, branch=True, fast=index % 4 >= 2)
        prompt = b"Raw-byte prefix " + bytes((index,)) + b": "
        observed = bytes((index, 255, 0))
        a = active.forecast_trace(prompt, observed)
        b = control.forecast_trace(prompt, observed + b"; tail")
        difference = float((a - b[:len(a)]).abs().max())
        maximum = max(maximum, difference)
        before = control.run(prompt, ungraded_candidate, candidates=1, max_bytes=5).selected
        after = active.run(prompt, ungraded_candidate, candidates=2, max_bytes=5).candidates[0]
        if difference or (before.raw, before.logprob) != (after.raw, after.logprob):
            failures.append(index)
    return dict(seeds=100, max_diff=maximum, fails=failures)


def boundary_flag_off(raw, work, parent):
    snapshot = work / "boundary.pt"
    snapshot.write_bytes(raw)
    command = [
        sys.executable, "-m", "nexus_expanse.cli", "search-verified", "--snapshot", str(snapshot),
        "--prompt-text", "Compute.\n4 + 5 = ", "--verifier", "arithmetic", "--candidates", "4",
        "--max-bytes", "12", "--always-wake", "--no-episodic",
    ]
    exact = {}
    for label, suffix in (("boundary", []), ("boundary_fast_kv", ["--fast-kv-cache"])):
        outputs = []
        for checkout in (parent, ROOT):
            report = json.loads(subprocess.check_output(command + suffix, cwd=checkout))
            report.pop("wall_ms")
            outputs.append(json.dumps(report, allow_nan=False).encode())
        exact[label] = outputs[0] == outputs[1]
    return exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if (git(ROOT, "rev-parse", "HEAD^") != BASE or git(ROOT, "status", "--porcelain")
            or git(args.parent, "rev-parse", "HEAD") != BASE or git(args.parent, "status", "--porcelain")
            or git(args.release, "rev-parse", "HEAD") != RELEASE or git(args.release, "status", "--porcelain")
            or out.is_relative_to(ROOT) or out.exists() or out.with_suffix(".intent.json").exists()
            or os.environ.get("PYTHONHASHSEED") != "0"):
        parser.error("use a clean frozen child, clean comparison checkouts and a new external output")
    binding = dict(source_commit=git(ROOT, "rev-parse", "HEAD"), source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   base_commit=BASE, release_commit=RELEASE, protocol_sha256=digest(PROTOCOL),
                   runner_sha256=digest(Path(__file__)))
    atomic(out.with_suffix(".intent.json"), binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="phase69-") as tmp:
        root = Path(tmp)
        control = {}
        for scope, source in (("phase65", args.parent), ("v315", args.release)):
            work = root / scope
            work.mkdir()
            control[scope] = cli_parity(work, source, os.environ.copy())
            control[scope].update(training_parity(work, source))
        boundary_raw = tiny_model(True, scripted=False).snapshot(snapshot_quant="int8")
        control["phase65"].update(boundary_flag_off(boundary_raw, root, args.parent))
    prefix = dict(legacy=run(), boundary=run_boundary(), branch=branch_prefix())
    math_bytes = sum(len(prompt) + len(answer) for domain, prompt, answer in tasks() if domain == "math")
    total_bytes = sum(len(prompt) + len(answer) for _, prompt, answer in tasks())
    assert math_bytes / total_bytes <= .15
    fixtures, artifacts = {}, {}
    with forbid_donor_forward() as guard:
        for name, flag in (("dense", False), ("boundary", True)):
            raw, checks = snapshot_checks(tiny_model(flag, scripted=True), snapshot_quant="int8")
            fixtures[name] = raw
            artifacts[name] = dict(snapshot_sha256=hashlib.sha256(raw).hexdigest(), checks=checks,
                                   int8_exact=NexusExpanseUnified.restore(raw).snapshot(snapshot_quant="int8") == raw,
                                   entropy_bits=check_profile(raw))
        rows = []
        for seed in SEEDS:
            comparisons = {name: compare(raw, seed) for name, raw in fixtures.items()}
            rows.append(dict(seed=seed, snapshots=comparisons))
            print(json.dumps({name: {k: row[k] for k in ("decoded_byte_ratio", "wall_clock_ratio", "accuracy_delta",
                                                        "greedy_exact")}
                              for name, row in comparisons.items()}), flush=True)
    decoded_passes = sum(all(item["decoded_byte_ratio"] <= .75 for item in row["snapshots"].values()) for row in rows)
    speed_passes = sum(all(item["wall_clock_ratio"] <= .80 for item in row["snapshots"].values()) for row in rows)
    accuracy_ok = all(item["accuracy_delta"] >= 0 and item["greedy_exact"] == item["task_count"]
                      for row in rows for item in row["snapshots"].values())
    engineering_ok = (all(item["max_diff"] == 0 and not item["fails"] for item in prefix.values())
                      and all(all(group.values()) for group in control.values())
                      and all(item["int8_exact"] for item in artifacts.values()) and guard.donor_forward_calls == 0)
    aggregate = {}
    for name in fixtures:
        samples = [row["snapshots"][name] for row in rows]
        record = dict(decoded_byte_ratio_mean=mean(row["decoded_byte_ratio"] for row in samples),
                      wall_clock_ratio_mean=mean(row["wall_clock_ratio"] for row in samples),
                      greedy_exact=sum(row["greedy_exact"] for row in samples))
        comparisons = [task for row in samples for task in row["tasks"]]
        record["domains"] = {}
        for domain, _, _ in tasks():
            subset = [task for task in comparisons if task["domain"] == domain]
            record["domains"][domain] = dict(tasks=len(subset),
                                             baseline_correct=sum(t["baseline_correct"] for t in subset),
                                             branching_correct=sum(t["branching_correct"] for t in subset))
        aggregate[name] = record
    atomic(out, dict(schema="nexus-phase69-entropy-boundary-branch-dev-v1", **binding,
                     fixture_artifacts=artifacts, prefix=prefix, flag_off=control, rows=rows, aggregate=aggregate,
                     math_byte_share=math_bytes / total_bytes, decoded_passes=decoded_passes, speed_passes=speed_passes,
                     accuracy_and_greedy_ok=accuracy_ok, donor_forward_calls=guard.donor_forward_calls,
                     measured_gate="PASS" if decoded_passes >= 4 and speed_passes >= 4
                     and accuracy_ok and engineering_ok else "FAIL"))


if __name__ == "__main__":
    main()
