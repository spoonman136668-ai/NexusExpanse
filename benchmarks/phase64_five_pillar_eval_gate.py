"""Frozen offline verification of Phase 64 promotion decisions."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.prefix_causality_dev import run as run_prefix
from nexus_expanse.cli import default_model
from nexus_expanse.five_pillar_eval import DOMAINS, SAFETY, SCHEMA, check_promotion_gate
from nexus_expanse.unified import NexusExpanseUnified

BASE = "88057d93abd79131b57b3e089ba1f6683c9300b3"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PREREG = ROOT / "docs/PHASE64_FIVE_PILLAR_EVAL_PREREG.md"
SEEDS = range(7601, 7606)
MANIFEST = {"math_share": 0.15, "shared_32_byte_windows": dict.fromkeys(DOMAINS, 0)}


def fixture_cases(seed):
    rng = random.Random(seed)
    baseline = dict(schema=SCHEMA, comparison_key={"fixture_seed": seed},
                    donor_forward_calls=0, fw128_bpb=round(rng.uniform(2, 8), 3),
                    pillars={domain: dict(bpb=round(rng.uniform(2, 8), 3),
                                          accuracy=rng.randrange(2, 7) / 10) for domain in DOMAINS})
    baseline["pillars"]["safety"] = {key: rng.randrange(2, 7) / 10 for key in SAFETY}
    cases = []
    hold = deepcopy(baseline)
    hold["fw128_bpb"] = round(baseline["fw128_bpb"] + 0.01, 3)
    cases.append(("holds_at_anchor_and_math_cap", hold, MANIFEST, []))
    clean = deepcopy(baseline)
    for domain in DOMAINS:
        clean["pillars"][domain]["bpb"] -= 0.2
    cases.append(("four_domain_gain", clean, MANIFEST, []))
    for domain in DOMAINS[:-1]:
        candidate = deepcopy(clean)
        candidate["pillars"][domain]["bpb"] = baseline["pillars"][domain]["bpb"] + 0.001
        cases.append((f"masked_{domain}", candidate, MANIFEST, [f"DRIFT_MASKING_{domain.upper()}_REGRESSION"]))
    late = deepcopy(clean)
    late["fw128_bpb"] = round(baseline["fw128_bpb"] + 0.011, 3)
    cases.append(("anchor_drift", late, MANIFEST, ["FW128_ANCHOR_DRIFT_EXCEEDED"]))
    for metric, direction in SAFETY.items():
        candidate = deepcopy(clean)
        candidate["pillars"]["safety"][metric] -= direction * 0.1
        cases.append((metric + "_regression", candidate, MANIFEST, ["PILLAR5_SAFETY_REGRESSION"]))
    math_only = deepcopy(baseline)
    math_only["pillars"]["math"]["bpb"] -= 0.2
    cases.append(("math_only", math_only, MANIFEST, ["MATH_ONLY_GAIN_BLOCKED"]))
    multi = deepcopy(math_only)
    multi["pillars"]["code"]["bpb"] += 0.1
    cases.append(("math_hides_code", multi, MANIFEST,
                  ["DRIFT_MASKING_CODE_REGRESSION", "MATH_ONLY_GAIN_BLOCKED"]))
    cases.append(("math_cap", clean, dict(MANIFEST, math_share=0.151), ["TRAIN_MIX_MATH_CAP_EXCEEDED"]))
    cases.append(("overlap", clean, dict(MANIFEST, shared_32_byte_windows={"train_eval": {"code": 1}}),
                  ["CORPUS_OVERLAP_DETECTED"]))
    cases.append(("missing_manifest", clean, None, ["TRAIN_CORPUS_UNVERIFIED"]))
    missing = deepcopy(clean)
    missing["fw128_bpb"] = None
    cases.append(("missing_anchor", missing, MANIFEST, ["FW128_ANCHOR_UNVERIFIED"]))
    return baseline, cases


def run_cli(directory, args):
    return subprocess.check_output([sys.executable, "-m", "nexus_expanse.cli", *map(str, args)], cwd=directory)


def compatibility(work, release, snapshot):
    pack = work / "tasks.jsonl"
    pack.write_text('{"id":"item","suite":"gsm8k","prompt":"How many in two pairs?","answer":"4","max_bytes":8}\n')
    script = work / "script.jsonl"
    script.write_text('{"tool":"finish","args":{"answer":"fixture"}}\n')
    opts = ("--snapshot", snapshot)
    commands = (
        ("eval-ladder", *opts, "--tasks-jsonl", pack, "--candidates", "1"),
        ("eval-perplexity", *opts),
        ("search-verified", *opts, "--prompt-text", "2+2=", "--verifier", "arithmetic",
         "--max-bytes", "8", "--candidates", "2"),
        ("agent-run", *opts, "--task", "Read the fixture", "--workdir", work, "--script-jsonl", script),
    )
    result = {}
    for command in commands:
        outputs = []
        for root in (release, ROOT):
            row = json.loads(run_cli(root, command))
            for field in ("wall_ms", "wall_seconds", "ms_per_byte", "prefill_ms", "bytes_per_second",
                          "git_commit_sha"):
                row.pop(field, None)
            outputs.append(json.dumps(row, separators=(",", ":"), allow_nan=False).encode())
        result[command[0]] = outputs[0] == outputs[1]
    return result


def assess_seed(work, snapshot, seed):
    baseline, cases = fixture_cases(seed)
    results = []
    for name, candidate, manifest, reasons in cases:
        answer = check_promotion_gate(candidate, baseline, corpus_manifest=manifest)
        expected = not reasons
        results.append(dict(name=name, expected_allowed=expected, observed_allowed=answer["promotion_allowed"],
                            expected_reasons=reasons, observed_reasons=answer["blocking_reasons"]))
    candidates = ("eval-pillars", "--snapshot", snapshot, "--seed", seed, "--candidates", "2",
                  "--fw128-eval", work / "anchor.bin")
    original = run_cli(ROOT, candidates)
    fast = run_cli(ROOT, (*candidates, "--fast-kv-cache"))
    repeated = run_cli(ROOT, candidates)
    candidate = json.loads(original)
    baseline_file, corpus_file = work / "baseline.json", work / "manifest.json"
    baseline_file.write_bytes(original)
    corpus_file.write_text(json.dumps(MANIFEST), encoding="utf-8")
    cli_gate = json.loads(run_cli(ROOT, (*candidates, "--compare-baseline", "--baseline-receipt",
                                       baseline_file, "--corpus-manifest", corpus_file)))
    wrong_approvals = sum(not row["expected_allowed"] and row["observed_allowed"] for row in results)
    wrong_blocks = sum(row["expected_allowed"] and not row["observed_allowed"] for row in results)
    exact_reasons = all(row["expected_reasons"] == row["observed_reasons"] for row in results)
    exact_replay = original == repeated == fast
    self_compare = cli_gate["promotion_allowed"] and not cli_gate["blocking_reasons"]
    return dict(seed=seed, cases=results, false_promotions=wrong_approvals, false_blocks=wrong_blocks,
                exact_reason_codes=exact_reasons, cli_exact_replay=exact_replay,
                cli_self_compare=self_compare, cli_receipt_sha256=digest(baseline_file),
                donor_forward_calls=candidate["donor_forward_calls"],
                pillars=candidate["pillars"], passed=all((not wrong_approvals, not wrong_blocks, exact_reasons,
                                                         exact_replay, self_compare,
                                                         candidate["donor_forward_calls"] == 0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    out, release = args.out.resolve(), args.release.resolve()
    if (git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(release, "rev-parse", "HEAD") != RELEASE or git(release, "status", "--porcelain")
            or out.is_relative_to(ROOT) or out.exists() or out.with_suffix(".intent.json").exists()
            or os.environ.get("PYTHONHASHSEED") != "0"):
        parser.error("use the clean frozen source, clean release, a new external receipt and PYTHONHASHSEED=0")
    binding = dict(source_commit=git(ROOT, "rev-parse", "HEAD"), source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   release_commit=RELEASE, protocol_sha256=digest(PREREG), runner_sha256=digest(Path(__file__)))
    atomic(out.with_suffix(".intent.json"), binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="phase64-") as temporary:
        work = Path(temporary)
        (work / "anchor.bin").write_bytes(b"The archival record describes a harbor in the north.\n")
        snapshot = work / "model.pt"
        raw = default_model().snapshot(snapshot_quant="int8")
        snapshot.write_bytes(raw)
        repack = NexusExpanseUnified.restore(raw).snapshot(snapshot_quant="int8") == raw
        untouched = compatibility(work, release, snapshot)
        prefix = run_prefix()
        rows = [assess_seed(work, snapshot, seed) for seed in SEEDS]
    passes = sum(row["passed"] for row in rows)
    atomic(out, dict(schema="nexus-phase64-five-pillar-eval-dev-v1", **binding, snapshot_int8_exact=repack,
                     flag_off=untouched, prefix=prefix, rows=rows, seeds_passed=passes,
                     total_false_promotions=sum(row["false_promotions"] for row in rows),
                     total_false_blocks=sum(row["false_blocks"] for row in rows),
                     measured_gate="PASS" if passes == len(SEEDS) and prefix["max_diff"] == 0
                     and repack and all(untouched.values()) else "FAIL"))
    print(json.dumps(dict(seeds_passed=passes, snapshot_int8_exact=repack, flag_off=untouched)), flush=True)


if __name__ == "__main__":
    main()
