"""Run the preregistered Phase 30 CPU evaluation ladder gate."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import platform
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate17_gpu_scaling_harness import git
from benchmarks.phase21_livebench_scoreboard import prefix_probe
from nexus_expanse import cli
from nexus_expanse.eval_ladder import SUITES, load_pack
from nexus_expanse.kv_cache import CandidateKVCache
from nexus_expanse.livebench_eval import CATEGORIES, iter_jsonl
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch

BASE = "01e0ea3ac134789fd22d18c81443ff1b16641681"
PREREG = ROOT / "docs/PHASE30_EVAL_LADDER_PREREG.md"
FIXTURE = ROOT / "benchmarks/fixtures/phase30_eval_ladder.jsonl"
TIMING = {"wall_seconds", "bytes_per_second"}


def truth_table():
    rows = {(row["suite"], row["id"]): row for row in iter_jsonl(FIXTURE)}
    pack = load_pack(FIXTURE)
    checks = []
    for suite, task in pack.tasks:
        row = rows[suite, task.id]
        for field, expected in (("positive", True), ("negative", False)):
            for text in row[field]:
                actual = task.verify(text.encode("utf-8")).passed
                checks.append(dict(suite=suite, id=task.id, expected=expected, actual=actual))
    return pack, checks


def run_cli(snapshot, ledger, budget):
    stdout = io.StringIO()
    with redirect_stdout(stdout):
        cli.main(["eval-ladder", "--device", "cpu", "--snapshot", str(snapshot), "--tasks-jsonl", str(FIXTURE),
                  "--always-wake", "--no-episodic", "--candidates", str(budget), "--ledger-jsonl", str(ledger)])
    return json.loads(stdout.getvalue())


def batch_prefix(engine, pack):
    delta = 0.0
    for _, task in pack.tasks:
        model = engine._restore()
        model.prefill(task.prompt, adapt=False)
        a, b = (model.stream.fork_candidates(7, max_appends=5) for _ in range(2))
        for step in range(5):
            history = [step + lane for lane in range(7)]
            left = a.append(history)
            right = b.append(history if step < 3 else [history[0], *[byte + 93 for byte in history[1:]]])
            compared = slice(None) if step < 3 else slice(1)
            delta = max(delta, float((left[compared] - right[compared]).abs().max()))
    return delta


def run(directory, source_sha):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pack, truth = truth_table()
    snapshot, repacked, ledger = [directory / name for name in ("original.pt", "repacked.pt", "ledger.jsonl")]
    raw, snapshot_parity = cli.snapshot_checks(cli.default_model(), snapshot_quant="int8")
    snapshot.write_bytes(raw)
    repacked.write_bytes(NexusExpanseUnified.restore(raw).snapshot(snapshot_quant="int8"))
    arms = {}
    batches = []
    append = CandidateKVCache.append

    def counted_append(cache, observed):
        batches.append(len(observed))
        return append(cache, observed)

    with patch.object(CandidateKVCache, "append", counted_append):
        for budget in (1, 8):
            start = len(batches)
            first = run_cli(snapshot, ledger, budget)
            repeated = run_cli(snapshot, ledger, budget)
            restored = run_cli(repacked, ledger, budget)
            counts = batches[start:]

            def canonical(report, omit):
                return {key: value for key, value in report.items() if key not in omit}

            arms[budget] = dict(first=first, repeated=repeated, restored=restored, batch_appends=len(counts),
                                batch_widths=sorted(set(counts)),
                                repeat_exact=canonical(first, TIMING) == canonical(repeated, TIMING),
                                round_trip_exact=canonical(first, TIMING | {"snapshot_sha256"})
                                == canonical(restored, TIMING | {"snapshot_sha256"}))
    ordered = [arm[mode] for arm in arms.values() for mode in ("first", "repeated", "restored")]
    rows = list(iter_jsonl(ledger))
    ledger_ok = rows == [{key: value for key, value in report.items() if key not in ("tasks", "unsupported")}
                         for report in ordered]
    fixture_sha, original_sha, repacked_sha = digest(FIXTURE), digest(snapshot), digest(repacked)
    ledger_ok = ledger_ok and all(
        row["git_commit_sha"] == source_sha and not row["git_dirty"] and row["tasks_sha256"] == fixture_sha
        and row["snapshot_sha256"] == (repacked_sha if index % 3 == 2 else original_sha)
        for index, row in enumerate(rows)
    )
    engine = VerifiedByteSearch(raw, always_wake=True, no_episodic=True)
    prefix = prefix_probe(engine, pack.tasks[0][1])
    batched_prefix_delta = batch_prefix(engine, pack)
    donor_calls = sum(report["donor_forward_calls"] for report in ordered)
    a, b = (arms[budget]["first"] for budget in (1, 8))
    greedy_exact = [t["greedy_hex"] for t in a["tasks"]] == [t["greedy_hex"] for t in b["tasks"]]
    expected_by_suite = dict.fromkeys(SUITES, 0)
    for check in truth:
        expected_by_suite[check["suite"]] += int(check["actual"] == check["expected"])
    gates = dict(
        truth_table=(not pack.unsupported and len(pack.tasks) == 12 and len(truth) == 36
                     and {task.category for suite, task in pack.tasks if suite == "livebench"} == set(CATEGORIES)
                     and all(expected_by_suite.values()) and all(t["expected"] == t["actual"] for t in truth)),
        exact_int8_snapshot=(snapshot_parity["exact_state"] and snapshot_parity["round_trip_probabilities"] == 0.0
                             and all(value == 0.0 for value in snapshot_parity["parity"].values())
                             and all(arm["round_trip_exact"] for arm in arms.values())),
        repeat_scores=all(arm["repeat_exact"] for arm in arms.values()),
        ledger_sha_pins=ledger_ok and len(rows) == 6,
        batched_k8=(not arms[1]["batch_appends"] and arms[8]["batch_appends"] > 0 and arms[8]["batch_widths"] == [7]),
        greedy_parity=greedy_exact,
        prefix_causality=prefix["seeds"] == 100 and prefix["max_diff"] == 0.0 and batched_prefix_delta == 0.0,
        zero_donor_forward=donor_calls == 0,
    )
    return dict(verdict="PASS" if all(gates.values()) else "FAIL", gates=gates, fixture_sha256=fixture_sha,
                torch_version=str(torch.__version__), python_version=platform.python_version(),
                candidate_budgets=arms, truth_table=truth, ledger=rows,
                snapshot_parity=snapshot_parity, prefix=prefix, batched_prefix_max_diff=batched_prefix_delta,
                donor_forward_calls=donor_calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    intent = out.with_suffix(".intent.json")
    head = git("rev-parse", "HEAD").decode().strip()
    if (out.is_relative_to(ROOT) or out.exists() or intent.exists() or git("status", "--porcelain")
            or git("rev-parse", "HEAD^").decode().strip() != BASE or not git("ls-tree", head, str(PREREG.relative_to(ROOT)))):
        parser.error("run from the clean Phase 30 preregistration commit with a fresh external output")
    binding = dict(base=BASE, source_commit=head, source_tree=git("rev-parse", "HEAD^{tree}").decode().strip(),
                   prereg_sha256=digest(PREREG), fixture_sha256=digest(FIXTURE))
    atomic(intent, binding)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        result = run(Path(work), head)
    atomic(out, dict(**result, binding=binding))
    print(json.dumps(dict(file=str(out), verdict=result["verdict"], gates=result["gates"])))
    raise SystemExit(result["verdict"] != "PASS")


if __name__ == "__main__":
    main()
