"""Frozen public-only execution-feedback fixture gate."""

import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import torch

from benchmarks.prefix_causality_dev import run as probes
from nexus_expanse.cli import default_model
from nexus_expanse.code_repair import PublicPython, run
from nexus_expanse.verified_search import VerifiedByteSearch, make_verifier, ungraded_candidate
from test_phase43_code_repair import ScriptedCodeSearch, UNSAFE, options

BASE = "cf773b8f737ebd7bafa0506680fc5bf1b1e0901a"
SEEDS = (5501, 5502, 5503, 5504, 5505)


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def score(seed):
    rng = random.Random(seed)
    totals = dict(baseline_correct=0, repaired_correct=0, clean_tasks_preserved=0,
                  unsafe_rejected=0, unsafe_total=0, donor_forward_calls=0, max_repairs=0)
    cases = []
    for index in range(6):
        n, shown, withheld = rng.sample(range(4, 30), 3)
        prompt = f"# >>> f({shown})\n# {shown*n}\ndef f(x):\n".encode()
        right = f"\n    y = x * {n}\n    return y\n\n".encode()
        if index < 2:
            initial = f"\n    y = x + {n}\n    return y\n\n".encode()
        elif index < 4:
            initial = b"\n    y = (\n    return y\n\n"
        else:
            initial = right
        hidden = [{"args": [withheld], "expected": withheld*n},
                  {"args": [-withheld], "expected": -withheld*n}]
        opts = options(seed=seed+64*index, candidates=8)
        ordinary = {k: v for k, v in opts.items() if k != "max_code_repairs"}
        baseline = ScriptedCodeSearch(initial).run(prompt, make_verifier("python_fn", prompt, hidden), **ordinary)
        engine = ScriptedCodeSearch(initial, [right])
        repaired = run(engine, prompt, PublicPython(prompt).bind_hidden(lambda: hidden), **opts)
        before, after = baseline.selected.verification.passed, repaired.selected.verification.passed
        totals["baseline_correct"] += before
        totals["repaired_correct"] += after
        totals["clean_tasks_preserved"] += before and after and baseline.selected.raw == repaired.selected.raw
        totals["donor_forward_calls"] += baseline.donor_forward_calls + repaired.donor_forward_calls
        count = repaired.process["code_repairs_applied"]
        totals["max_repairs"] = max(totals["max_repairs"], count)
        assert all(len(raw.raw) <= opts["max_bytes"] for raw in repaired.candidates)
        assert sum(len(candidate.raw) for candidate in repaired.candidates[7:]) <= opts["max_bytes"]
        cases.append(dict(task=index, baseline=before, repaired=after, repairs=count,
                          doctests=repaired.process["public_doctests_checked"]))
    for raw in UNSAFE:
        engine = ScriptedCodeSearch(raw, [raw])
        hidden_accessed = []

        def hidden(_raw):
            hidden_accessed.append(True)
            raise AssertionError("rejected unsafe candidate reached hidden verifier")

        result = run(engine, prompt, hidden, **options(seed=seed, candidates=8, max_code_repairs=1))
        totals["unsafe_total"] += 1
        totals["unsafe_rejected"] += (not result.process["public_passed"] and not hidden_accessed
                                      and result.process["code_repairs_applied"] == 1)
        totals["donor_forward_calls"] += result.donor_forward_calls
    passed = (totals["repaired_correct"] > totals["baseline_correct"] and totals["clean_tasks_preserved"] == 2
              and totals["unsafe_rejected"] == totals["unsafe_total"] and totals["max_repairs"] <= 2
              and totals["donor_forward_calls"] == 0)
    return dict(seed=seed, **totals, passed=passed, cases=cases)


def int8_check(seed):
    snapshot = default_model().snapshot(snapshot_quant="int8")
    engines = [VerifiedByteSearch(snapshot, always_wake=True, no_episodic=True) for _ in range(2)]
    prompt = b"# >>> f(1)\n# 2\ndef f(x):"
    def outputs(engine):
        trace = engine.forecast_trace(prompt, bytes(range(256)))
        result = run(engine, prompt, ungraded_candidate, **options(candidates=8, max_bytes=16, seed=seed))
        pairs = [(c.raw.hex(), c.logprob.hex()) for c in result.candidates], result.process
        return trace, pairs, result.donor_forward_calls
    a, b = [outputs(engine) for engine in engines]
    return dict(seed=seed, exact=torch.equal(a[0].view(torch.int64), b[0].view(torch.int64)) and a[1] == b[1],
                donor_forward_calls=a[2]+b[2], byte_alphabet=a[0].shape[-1])


CONTROL = r"""
from itertools import count
from types import SimpleNamespace
import sys, torch
from nexus_expanse import cli
from nexus_expanse.unified import NexusExpanseUnified
clock = count()
cli.time = SimpleNamespace(perf_counter=lambda: float(next(clock)))
git = cli.scaling.git
def controlled_git(*args):
    return sys.argv[1].encode() + b'\n' if args == ('rev-parse', '--verify', 'HEAD') else git(*args)
cli.scaling.git = controlled_git
if sys.argv[2] == 'logits':
    model = NexusExpanseUnified.restore(open(sys.argv[3], 'rb').read())
    logits = model.forward_neural(torch.arange(32)[None])[0]
    sys.stdout.buffer.write(logits.detach().numpy().tobytes())
else:
    cli.main(sys.argv[2:])
"""


def parity(baseline):
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        snapshot, ledger, pack = (directory / name for name in ("native.pt", "ledger.jsonl", "tasks.jsonl"))
        prompt = "# >>> f(2)\n# 4\ndef f(x):"
        tests = [{"args": [4], "expected": 8}]
        pack.write_text(json.dumps(dict(suite="humaneval", id="one", prompt=prompt,
                                        tests=tests, max_bytes=32)) + "\n")
        output, audit = directory / "train.bin", directory / "audit.jsonl"
        pairs = []
        for root in (baseline, ROOT):
            snapshot.unlink(missing_ok=True)
            ledger.unlink(missing_ok=True)
            output.unlink(missing_ok=True)
            audit.unlink(missing_ok=True)

            def call(*args):
                return subprocess.check_output([sys.executable, "-c", CONTROL, BASE, *map(str, args)], cwd=root)

            off = [] if root == baseline else []
            stdout = call("verify", "--snapshot-quant", "int8", "--save-snapshot", snapshot, *off)
            logits = call("logits", snapshot)
            ladder = call("eval-ladder", "--snapshot", snapshot, "--tasks-jsonl", pack,
                          "--ledger-jsonl", ledger, "--always-wake", "--no-episodic", "--candidates", "2")
            search = call("search-verified", "--snapshot", snapshot, "--prompt-text", prompt, "--verifier",
                          "python_fn", "--tests-json", json.dumps(tests), "--max-bytes", "16", "--candidates", "2")
            harvest = call("harvest-verified", "--snapshot", snapshot, "--tasks-jsonl", pack,
                           "--out-bin", output, "--out-jsonl", audit, "--max-bytes", "16", "--candidates", "2")
            pairs.append(dict(verify_stdout=stdout, int8_snapshot=snapshot.read_bytes(), search_stdout=search,
                              harvest_stdout=harvest, harvest_output=output.read_bytes(), harvest_audit=audit.read_bytes(),
                              logits=logits, ladder_stdout=ladder, ledger=ledger.read_bytes()))
        return {k: dict(exact=a == pairs[1][k], bytes=len(a), sha256=hashlib.sha256(a).hexdigest())
                for k, a in pairs[0].items()}


def main(baseline):
    if (git(baseline, "rev-parse", "HEAD") != BASE or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(ROOT, "status", "--porcelain") or git(baseline, "status", "--porcelain")):
        raise SystemExit("expected clean committed source and v3.6.0 baseline")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prefix = probes()
    off = parity(baseline)
    rows = []
    for seed in SEEDS:
        row = score(seed)
        rows.append(row)
        print(f"{seed} {row['baseline_correct']} -> {row['repaired_correct']}", file=sys.stderr, flush=True)
    print(json.dumps(dict(schema="nexus-phase43-code-repair-dev-v1",
                          source_sha=git(ROOT, "rev-parse", "HEAD"), source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                          baseline_sha=BASE, seeds=rows, seeds_passed=sum(row["passed"] for row in rows),
                          int8=[int8_check(seed) for seed in SEEDS], prefix=prefix, flag_off=off, K=8,
                          torch=str(torch.__version__)), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
