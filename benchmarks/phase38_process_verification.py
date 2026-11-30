"""Frozen CPU gate for multi-statement grading and reference-blind process selection."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase34_bounded_agentic_runtime import prefix_check, write_jsonl
from nexus_expanse import cli, python_fn_sandbox
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch, make_verifier

BASE = "fafde935db10c2d499a0b691e114025b10885dac"
INITIAL_FREEZE = "514e452d320565cd6e99a4836c527c35684b4764"
DETERMINISTIC_FREEZE = "2dcc438e93dab5e7b3819cf3f82d7d629512fe18"
LIVE_PARSER_PARENT = "d2cdcc63961ffdfde046de0a926cbdabc087f2f6"
LIVE_PARSER_FIRST_FREEZE = "cda0673a04fee6caf4dffbcc587d256fce5870fe"
SEEDS = range(4901, 4906)
PROTOCOL = "docs/PHASE38_PROCESS_VERIFICATION_PREREG.md"


def invoke(*args):
    output = io.StringIO()
    with redirect_stdout(output):
        cli.main(list(map(str, args)))
    return json.loads(output.getvalue())


def python_check(seed):
    values = [seed % 9, 2, 3, 4, 5]
    expected = sum(x for x in values if x % 2)
    verify = make_verifier("python_fn", b"def f(x):\n    ", [dict(args=[values], expected=expected)])
    valid = [
        b"total = 0\nfor n in x:\n    if n % 2:\n        total += n\nreturn total",
        b"i = 0\n    total = 0\n    while i < len(x):\n        if x[i] % 2:\n            total += x[i]\n        i += 1\n    return total",
        b"indices = {i: n for i, n in enumerate(x) if n % 2}\nreturn sum([indices[k] for k in {i for i in indices}])",
    ]
    unsafe = [b"import os\nreturn 0", b"n = open('forbidden')\nreturn 0",
              b"return __import__('os')", b"return 0 if x else x.__class__"]
    wrong = [b"total = 0\nreturn total", b"total = 0\nfor n in x:\n    total += n\nreturn total"]
    cases = {name:[verify(raw)._asdict() for raw in group]
             for name, group in (("valid", valid), ("unsafe", unsafe), ("wrong", wrong))}
    loop = verify(b"while True:\n    pass\nreturn 0")
    with patch.object(python_fn_sandbox, "TIMEOUT", 0.001):
        deadline = verify(valid[0])
    return dict(**cases, loop=loop._asdict(), deadline=deadline._asdict(),
                passed=all(row["passed"] for row in cases["valid"])
                and not any(row["passed"] for group in ("unsafe", "wrong") for row in cases[group])
                and loop.error == "Python instruction budget exhausted" and deadline.error == "Python sandbox timed out")


def process_check(directory, seed, snapshot):
    rng = random.Random(seed)
    a, b = rng.randrange(20, 70), rng.randrange(20, 70)
    correct, wrong = a+b, a+b-4
    prompt = f"{a}+{b}="
    rows = [
        (f"<think>{a}+{b}={wrong}</think>\n{wrong}", -.01),
        (f"<think>{a}+{b}={wrong}</think>\n{correct}", -.05),
        (f"<think>70 x 2 = 139</think>\n{wrong}", -.1),
        (f"<think>{a}+{b}={correct}</think>\n{wrong}", -.6),
        (f"<think>{a}+{b}={correct}</think>\n{correct}", -.8),
        (f"<think>70 x 2 = 140</think>\n{correct}", -.9),
        (f"<think><<4*2=8>></think>\n{correct}", -1.05),
        (f"<think>I estimated the total.</think>\n{wrong}", -1.1),
    ]
    live, ladder = directory / "live.jsonl", directory / "ladder.jsonl"
    live_row = dict(question_id="arithmetic", category="math", turns=[prompt])
    write_jsonl(live, [live_row])
    write_jsonl(ladder, [
        dict(suite="gsm8k", id="gsm", prompt=prompt, answer=correct),
        dict(suite="math500", id="math500", prompt=prompt, answer=correct),
        dict(suite="livebench", **live_row),
    ])
    common = ("--snapshot", snapshot, "--candidates", 8, "--process-verify", "--no-episodic")
    arms = {}
    for command, args in (
        ("search-verified", ("--prompt-text", prompt, "--verifier", "arithmetic")),
        ("eval-livebench", ("--tasks-jsonl", live)),
        ("eval-ladder", ("--tasks-jsonl", ladder)),
    ):
        proposals = iter(rows * (3 if command == "eval-ladder" else 1))

        def proposal(_engine, _prompt, _limit, _stop, _temperature, _top_p, _generator, *, allow_think):
            assert allow_think
            raw, logprob = next(proposals)
            return raw.encode(), logprob

        with patch.object(VerifiedByteSearch, "_proposal", proposal):
            report = invoke(command, *common, *args)
        tasks = report.get("tasks", [report])
        arms[command] = dict(passed=sum(task["process_verification"]["selected_index"] == 4
                                       and task.get("passed", task.get("verified")) for task in tasks),
                             total=len(tasks), donor_forward_calls=report["donor_forward_calls"],
                             selected=[task["selected_hex"] for task in tasks],
                             selection=[task["process_verification"] for task in tasks])
    correct_count = sum(arm["passed"] for arm in arms.values())
    raw_passed = int(int(max(rows, key=lambda item: item[1])[0].splitlines()[-1]) == correct)
    return dict(process_correct=correct_count, raw_correct=raw_passed*5, total=5,
                passed=correct_count == 5 and raw_passed == 0
                and not any(arm["donor_forward_calls"] for arm in arms.values()), arms=arms)


def parity(directory, baseline, snapshot):
    live, ladder = directory / "legacy-live.jsonl", directory / "legacy-ladder.jsonl"
    write_jsonl(live, [dict(question_id="arithmetic", category="math", turns=["1+2="], max_bytes=4)])
    write_jsonl(ladder, [
        dict(suite="gsm8k", id="scalar", prompt="1+2=", answer=3, max_bytes=4),
        dict(suite="humaneval", id="python", prompt="def f(x):", tests=[dict(args=[1], expected=2)], max_bytes=16),
    ])
    program = """import itertools, sys
from unittest.mock import patch
from nexus_expanse import cli
clock = itertools.count()
def git(*args):
    return (sys.argv[1] + "\\n").encode() if args[0] == "rev-parse" else b""
with patch("time.perf_counter", side_effect=lambda: float(next(clock))), patch.object(cli.scaling, "git", git):
    cli.main(sys.argv[2:])
"""
    results = {}
    for command, args in (
        ("search-verified", ("--prompt-text", "1+2=", "--verifier", "arithmetic", "--max-bytes", 4)),
        ("eval-livebench", ("--tasks-jsonl", live, "--max-bytes", 4)),
        ("eval-ladder", ("--tasks-jsonl", ladder)),
    ):
        outputs, ledgers = [], []
        for index, root in enumerate((baseline, ROOT)):
            ledger = directory / f"legacy-{index}.jsonl"
            extra = ("--ledger-jsonl", ledger) if command == "eval-ladder" else ()
            cmd = (command, "--snapshot", snapshot, "--candidates", 1, "--always-wake", "--no-episodic", *args, *extra)
            outputs.append(subprocess.check_output([sys.executable, "-c", program, BASE, *map(str, cmd)], cwd=root))
            if extra:
                ledgers.append(ledger.read_bytes())
        results[command] = dict(exact=outputs[0] == outputs[1] and (not ledgers or ledgers[0] == ledgers[1]),
                                donor_forward_calls=json.loads(outputs[1])["donor_forward_calls"])
    return results


def check(directory, seed, baseline):
    directory.mkdir()
    torch.manual_seed(seed)
    core = scaling.model_for(scaling.Geometry(seed, 32, 32, 1, 1, 1, 1),
                             "causal_attention_monarch", torch.device("cpu"))
    model = scaling.build_unified(core, {scaling.STREAM:b"Arithmetic and functions.\n" * 8})
    snapshot = directory / "native.pt"
    raw = model.snapshot(snapshot_quant="int8")
    snapshot.write_bytes(raw)
    with forbid_donor_forward() as guard:
        native = NexusExpanseUnified.restore(raw)
        replay = raw == native.snapshot(snapshot_quant="int8")
        prefix = prefix_check(raw, seed)
        python = python_check(seed)
        math = process_check(directory, seed, snapshot)
        legacy = parity(directory, baseline, snapshot) if seed == SEEDS.start else None
    return dict(seed=seed, snapshot_sha256=digest(snapshot), python=python, math=math,
                prefix=prefix, exact_int8=replay, legacy=legacy, donor_forward_calls=guard.donor_forward_calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    baseline, out = args.baseline.resolve(), args.out.resolve()
    log, intent = out.with_suffix(".pytest.log"), out.with_suffix(".intent.json")

    def git(root, *args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    source = git(ROOT, "rev-parse", "HEAD")
    if (out.is_relative_to(ROOT) or any(path.exists() for path in (out, log, intent))
            or git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != LIVE_PARSER_FIRST_FREEZE
            or git(ROOT, "rev-parse", f"{LIVE_PARSER_FIRST_FREEZE}^") != LIVE_PARSER_PARENT
            or git(ROOT, "rev-parse", f"{LIVE_PARSER_PARENT}^") != DETERMINISTIC_FREEZE
            or git(ROOT, "rev-parse", f"{DETERMINISTIC_FREEZE}^") != INITIAL_FREEZE
            or git(ROOT, "rev-parse", f"{INITIAL_FREEZE}^") != BASE
            or git(baseline, "rev-parse", "HEAD") != BASE or git(baseline, "status", "--porcelain")):
        parser.error("use the clean live-parser freeze, a clean baseline, and fresh external output")
    binding = dict(source_sha=source, baseline_sha=BASE, initial_freeze_sha=INITIAL_FREEZE,
                   deterministic_freeze_sha=DETERMINISTIC_FREEZE, live_parser_parent_sha=LIVE_PARSER_PARENT,
                   live_parser_first_freeze_sha=LIVE_PARSER_FIRST_FREEZE,
                   protocol_sha256=digest(ROOT / PROTOCOL),
                   benchmark_sha256=digest(Path(__file__)), torch=str(torch.__version__))
    atomic(intent, dict(binding=binding, seeds=list(SEEDS)))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = []
    with tempfile.TemporaryDirectory(prefix="phase38-") as tmp, log.open("xb") as output:
        tests = subprocess.Popen(["pytest", "-q"], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        for seed in SEEDS:
            try:
                row = check(Path(tmp) / str(seed), seed, baseline)
            except (Exception, SystemExit) as exc:
                row = dict(seed=seed, error=f"{type(exc).__name__}: {exc}")
            seeds.append(row)
            print(seed, {key:row.get(key) for key in ("error", "exact_int8", "donor_forward_calls")}, flush=True)
        code = tests.wait()
    summary = log.read_text(encoding="utf-8").strip().splitlines()[-1]
    frozen = source == git(ROOT, "rev-parse", "HEAD") and not git(ROOT, "status", "--porcelain")
    engineering = frozen and code == 0 and all(
        "error" not in row and row["python"]["passed"] and row["prefix"]["max_diff"] == 0.0
        and row["exact_int8"] and row["donor_forward_calls"] == 0
        and (row["legacy"] is None or all(item["exact"] and item["donor_forward_calls"] == 0
                                         for item in row["legacy"].values()))
        for row in seeds)
    wins = sum(row.get("math", {}).get("passed", False) for row in seeds)
    verdict = "PASS" if engineering and wins >= 4 else "FAIL"
    atomic(out, dict(verdict=verdict, engineering="PASS" if engineering else "FAIL", binding=binding,
                     frozen_source_verified=frozen, process_win_seeds=wins, seeds=seeds,
                     pytest=dict(command="pytest -q", exit_code=code, summary=summary, stdout_sha256=digest(log))))
    print(verdict, summary, flush=True)
    return int(verdict != "PASS")


if __name__ == "__main__":
    sys.exit(main())
