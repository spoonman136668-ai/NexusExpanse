"""Frozen Phase 39b accuracy-first CPU qualification."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase39_dream_replay import BASE, FIXTURES, SEEDS, check, git

PRIOR = "056d932b087a09ad313d0d93bc859c728bcfc4c2"
PROTOCOL = ROOT / "docs/PHASE39B_ACCURACY_FIRST_PREREG.md"


def criteria(heldout):
    default, policy = heldout["default"], heldout["policy"]
    return dict(accuracy_preserved=20 * (default["passed"] - policy["passed"]) <= default["total"],
                byte_reduction=4 * policy["decoded_bytes"] <= 3 * default["decoded_bytes"],
                efficiency_win=(policy["passed"] * default["decoded_bytes"]
                                > default["passed"] * policy["decoded_bytes"]))


def qualify(*, prior=PRIOR, protocol=PROTOCOL, benchmark=Path(__file__), stage_histories=None,
            seeds=SEEDS, score=criteria, use_runnable_baseline=False, parity_all_seeds=False,
            staged_fixture_adapter=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline, out = args.baseline.resolve(), args.out.resolve()
    log, intent = out.with_suffix(".pytest.log"), out.with_suffix(".intent.json")
    source = git(ROOT, "rev-parse", "HEAD")
    if (out.is_relative_to(ROOT) or out.is_relative_to(baseline)
            or any(path.exists() for path in (out, log, intent))
            or git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != prior
            or git(ROOT, "rev-parse", "v3.4.0^{commit}") != BASE
            or git(baseline, "rev-parse", "HEAD") != BASE or git(baseline, "status", "--porcelain")):
        parser.error("require the clean direct-child freeze, exact v3.4.0 baseline, and fresh external output")
    binding = dict(source_sha=source, baseline_sha=BASE, prior_sha=prior,
                   tree_sha=git(ROOT, "rev-parse", "HEAD^{tree}"), protocol_sha256=digest(protocol),
                   fixture_sha256=digest(FIXTURES), benchmark_sha256=digest(benchmark),
                   shared_harness_sha256=digest(ROOT / "benchmarks/phase39_dream_replay.py"),
                   qualification_harness_sha256=digest(Path(__file__)),
                   torch=str(torch.__version__))
    if staged_fixture_adapter is not None:
        binding["staged_fixture_sha256"] = digest(staged_fixture_adapter)
    objective = dict(name="accuracy_first", max_accuracy_drop=0.0)
    comparator = "recorded_default"
    if stage_histories is not None:
        comparator = "runnable_reference_blind" if use_runnable_baseline else "historical_verifier_first"
    parity_seeds = tuple(seeds) if parity_all_seeds else (seeds[0],)
    atomic(intent, dict(binding=binding, seeds=list(seeds), objective=objective,
                        comparator=comparator, flag_off_parity_seeds=list(parity_seeds)))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    with tempfile.TemporaryDirectory(prefix="phase39b-") as tmp, log.open("xb") as output:
        tests = subprocess.Popen(["pytest", "-q"], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        for seed in seeds:
            try:
                options = {} if stage_histories is None else {"histories_fn": stage_histories}
                row = check(Path(tmp) / str(seed), seed, baseline, source, objective="accuracy_first",
                            check_flag_off=seed in parity_seeds, **options)
                arms = row["heldout"]
                if comparator == "historical_verifier_first":
                    arms = dict(arms, default=row["historical_default"]["heldout"])
                row["criteria"] = score(arms)
                row["all_criteria_met"] = all(row["criteria"].values())
            except (Exception, SystemExit) as exc:
                row = dict(seed=seed, error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
            print(seed, row.get("criteria", row.get("error")), flush=True)
        code = tests.wait()
    prefix = subprocess.run([sys.executable, str(ROOT / "benchmarks/prefix_causality_dev.py")],
                            cwd=ROOT, capture_output=True, check=False)
    try:
        standalone = json.loads(prefix.stdout)
    except ValueError:
        standalone = dict(error="prefix benchmark returned no valid JSON")
    test_lines = log.read_text(encoding="utf-8").strip().splitlines()
    summary = test_lines[-1] if test_lines else "no pytest output"
    frozen = source == git(ROOT, "rev-parse", "HEAD") and not git(ROOT, "status", "--porcelain")
    engineering = (frozen and code == 0 and prefix.returncode == 0 and standalone.get("seeds") == 100
                   and standalone.get("max_diff") == 0.0 and standalone.get("fails") == []
                   and standalone.get("source_sha") == source and all(
                       "error" not in row and all(row[k] for k in (
                           "provenance", "heldout_label_isolation", "native_log_valid",
                           "policy_applied", "policy_replay_exact", "exact_int8"))
                       and (stage_histories is None
                            or row["staged_simulation_exact"] and row["runnable_baseline_in_grid"])
                       and row["prefix"]["max_diff"] == 0.0 and row["prefix"]["probes"] == 20
                       and row["donor_forward_calls"] == 0
                       and (row["seed"] not in parity_seeds or (
                           row["legacy"] is not None
                           and set(row["legacy"]) == {"search-verified", "eval-livebench", "eval-ladder"}
                           and all(
                               item["exact"] and item["donor_forward_calls"] == 0
                               for item in row["legacy"].values())))
                       for row in rows))
    wins = sum(row.get("all_criteria_met", False) for row in rows)
    scientific = wins >= 4
    verdict = "PASS" if engineering and scientific else "FAIL"
    atomic(out, dict(verdict=verdict, engineering="PASS" if engineering else "FAIL",
                     scientific="PASS" if scientific else "FAIL", objective=objective, binding=binding,
                     comparator=comparator, flag_off_parity_seeds=list(parity_seeds),
                     frozen_source_verified=frozen, all_criteria_seeds=wins, seeds=rows,
                     standalone_prefix=standalone, pytest=dict(command="pytest -q", exit_code=code,
                                                               summary=summary, stdout_sha256=digest(log))))
    print(verdict, summary, flush=True)
    return int(verdict != "PASS")


if __name__ == "__main__":
    sys.exit(qualify())
