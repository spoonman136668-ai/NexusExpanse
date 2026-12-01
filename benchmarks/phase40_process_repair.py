"""Frozen Phase 40 CPU protocol. The fixture decoder has no corpus or live model claims."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import torch

from benchmarks.prefix_causality_dev import run as prefix_probes
from nexus_expanse.cli import default_model
from nexus_expanse.verified_search import VerifiedByteSearch, grade_process, ungraded_candidate
from nexus_expanse.eval_ladder import pack_from_rows
from test_phase40_process_repair import ScriptedByteSearch

BASE = "a9e2156fb935f4c42087b59595fc7dcfdaeb46dd"
SEEDS = (5201, 5202, 5203, 5204, 5205)
K, MAX_BYTES, MAX_REPAIRS = 8, 128, 2
VOLATILE = {"git_commit_sha", "wall_seconds", "wall_ms", "bytes_per_second"}


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def fixture(seed):
    rng = random.Random(seed)
    for index in range(5):
        a, b, c = rng.sample(range(12, 82), 3)
        clean = index >= 3
        setup = f"<think><<{a}+{b}={a+b}>> <<{a+b}*{c}="
        total = (a + b) * c
        slip = total + rng.choice((-11, -9, -7, 9, 11))

        def draft(intermediate):
            return f"{setup}{intermediate}>></think>\n{intermediate}\n".encode()

        prompt = f"Combine {a} and {b}, then multiply by {c}."
        engine = ScriptedByteSearch(draft(total)) if clean else ScriptedByteSearch(draft(slip), draft(total))
        _, task = pack_from_rows([dict(suite="gsm8k", id=f"case-{index}", prompt=prompt, answer=total)]).tasks[0]
        yield engine, task, clean


def score(seed):
    scores = dict(verify_only_correct=0, repaired_correct=0,
                  verify_only_false_equations=0, repaired_false_equations=0,
                  clean_tasks=0, clean_tasks_preserved=0, donor_forward_calls=0,
                  max_candidate_bytes=0, max_repairs_applied=0)
    bounds = True
    cases = []
    for engine, task, clean in fixture(seed):
        options = dict(candidates=K, seed=seed, max_bytes=MAX_BYTES, allow_think=True, stop_bytes=task.stop)
        baseline = grade_process(engine.run(task.prompt, ungraded_candidate, **options), task.verify, task.stop)
        repair = engine.run(task.prompt, task.verify, **options, process_repair=True, max_repairs=MAX_REPAIRS)
        scores["clean_tasks"] += int(clean)
        scores["clean_tasks_preserved"] += int(clean and baseline.selected.raw == repair.selected.raw
                                             and baseline.selected.verification.passed
                                             and repair.selected.verification.passed)
        row = dict(id=task.id, clean=clean)
        for name, result in (("verify_only", baseline), ("repaired", repair)):
            evidence = result.process["candidates"]
            row[f"{name}_correct"] = result.selected.verification.passed
            row[f"{name}_false_equations"] = sum(item["false_equations"] for item in evidence)
            scores[f"{name}_correct"] += int(row[f"{name}_correct"])
            scores[f"{name}_false_equations"] += row[f"{name}_false_equations"]
            scores["donor_forward_calls"] += result.donor_forward_calls
        row["candidate_bytes"] = [len(c.raw) for c in repair.candidates]
        row["repairs_applied"] = [c.repairs_applied for c in repair.candidates]
        scores["max_candidate_bytes"] = max(scores["max_candidate_bytes"], *row["candidate_bytes"])
        scores["max_repairs_applied"] = max(scores["max_repairs_applied"], *row["repairs_applied"])
        bounds &= len(repair.candidates) == K and all(
            0 <= c.repairs_applied <= MAX_REPAIRS and len(c.raw) <= MAX_BYTES for c in repair.candidates)
        cases.append(row)
    passed = (scores["repaired_correct"] > scores["verify_only_correct"]
              and all(case["repaired_false_equations"] < case["verify_only_false_equations"]
                      for case in cases if not case["clean"])
              and scores["clean_tasks_preserved"] == scores["clean_tasks"]
              and bounds and scores["donor_forward_calls"] == 0)
    return dict(seed=seed, **scores, bounds=bounds, passed=passed, cases=cases)


def paired_cli(baseline, directory, snapshot):
    pack = directory / "tasks.jsonl"
    pack.write_text(json.dumps(dict(suite="gsm8k", id="one", prompt="What is 2+3?", answer=5)) + "\n")
    comparisons = {}
    for command in ("eval-ladder", "search-verified", "harvest-verified"):
        pair = []
        for label, root in (("baseline", baseline), ("candidate", ROOT)):
            ledger = directory / f"{label}.ledger"
            output = directory / f"{label}.bin"
            audit = directory / f"{label}.audit"
            args = {
                "eval-ladder": ("--tasks-jsonl", pack, "--ledger-jsonl", ledger, "--process-verify"),
                "harvest-verified": ("--tasks-jsonl", pack, "--out-bin", output, "--out-jsonl", audit, "--max-bytes", 16),
                "search-verified": ("--prompt-text", "2+3=", "--verifier", "arithmetic", "--max-bytes", 16,
                                    "--process-verify"),
            }[command]
            stdout = subprocess.check_output([sys.executable, "-m", "nexus_expanse.cli", command,
                                             "--snapshot", str(snapshot), "--candidates", "2", "--always-wake",
                                             "--no-episodic", *map(str, args)], cwd=root,
                                            env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
            artifacts = {p.suffix: p.read_bytes() for p in (ledger, output, audit) if p.exists()}
            pair.append(dict(stdout=stdout, **artifacts))
        for key in pair[0].keys() | pair[1].keys():
            left, right = (row[key] for row in pair)
            differing = []
            stable_equal = left == right
            if key in ("stdout", ".ledger"):
                a, b = map(json.loads, (left, right))
                differing = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
                # Preserve field order while excluding only predeclared metadata fields.
                stable_equal = json.dumps({k: v for k, v in a.items() if k not in VOLATILE}) == json.dumps(
                    {k: v for k, v in b.items() if k not in VOLATILE})
            comparisons[f"{command}/{key}"] = dict(literal_equal=left == right, stable_equal=stable_equal,
                                                    differing_fields=differing,
                                                    baseline_sha256=hashlib.sha256(left).hexdigest(),
                                                    candidate_sha256=hashlib.sha256(right).hexdigest())
    return comparisons


def int8_replay(snapshot):
    prompt = b"2+3="
    engines = [VerifiedByteSearch(snapshot, always_wake=True, no_episodic=True) for _ in range(2)]
    traces = [engine.forecast_trace(prompt, bytes(range(256))) for engine in engines]
    runs = [engine.run(prompt, ungraded_candidate, candidates=K, max_bytes=32,
                       seed=5201, process_repair=True) for engine in engines]
    return dict(forecast_bit_exact=torch.equal(traces[0].view(torch.int64), traces[1].view(torch.int64)),
                raw_logprob_bit_exact=[(c.raw, c.logprob.hex()) for c in runs[0].candidates]
                == [(c.raw, c.logprob.hex()) for c in runs[1].candidates],
                byte_alphabet=traces[0].shape[-1], donor_forward_calls=sum(r.donor_forward_calls for r in runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    baseline = args.baseline.resolve()
    source_sha = git(ROOT, "rev-parse", "HEAD")
    if git(ROOT, "status", "--porcelain") or git(baseline, "status", "--porcelain") or git(
            baseline, "rev-parse", "HEAD") != BASE:
        raise SystemExit("gate requires a clean committed candidate and exact clean baseline")
    torch.set_num_threads(1)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        snapshot = directory / "int8.pt"
        snapshot.write_bytes(default_model().snapshot(snapshot_quant="int8"))
        parity = paired_cli(baseline, directory, snapshot)
        native_replay = int8_replay(snapshot.read_bytes())
        snapshot_hash = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    probes = prefix_probes()
    seeds = [score(seed) for seed in SEEDS]
    print(json.dumps(dict(schema="nexus-phase40-process-repair-dev-v1", source_sha=source_sha,
                          tree_sha=git(ROOT, "rev-parse", "HEAD^{tree}"), baseline_sha=BASE,
                          python=sys.version.split()[0], torch=str(torch.__version__), platform=sys.platform,
                          snapshot_sha256=snapshot_hash, K=K, max_repairs=MAX_REPAIRS, max_bytes=MAX_BYTES,
                          seeds=seeds, seeds_passed=sum(result["passed"] for result in seeds),
                          flag_off=parity, int8_replay=native_replay, prefix=probes,
                          elapsed_seconds=time.perf_counter() - started), indent=2))


if __name__ == "__main__":
    main()
