"""Frozen CPU qualification of Tier 3 adapters and the bounded tool loop."""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.dev_artifacts import atomic, digest
from nexus_expanse import cli
from nexus_expanse.agent_sandbox import execute_tool
from nexus_expanse.agentic_eval import make_task
from nexus_expanse.livebench_eval import iter_jsonl
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch

BASE = "3f66907608a5d17cef8569de8ac1152916f867e9"
PREREG = ROOT / "docs/PHASE34_BOUNDED_AGENTIC_RUNTIME_PREREG.md"
LEGACY = ROOT / "benchmarks/fixtures/phase30_eval_ladder.jsonl"
SEEDS = range(4501, 4506)


def invoke(*argv):
    output = io.StringIO()
    with redirect_stdout(output):
        cli.main(list(map(str, argv)))
    return json.loads(output.getvalue())


def action(tool, **args):
    return dict(tool=tool, args=args)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")


def tier3_fixtures(seed):
    rng = random.Random(seed)
    values = [rng.randrange(-20, 80) for _ in range(12)]
    source = "\n".join(map(str, values)) + "\n"
    expected = str(sum(values)) + "\n"
    terminal = dict(suite="terminal_sandbox", id="workspace-sum",
                    prompt="Read in/values.txt and write their integer sum to total.txt, ending in a newline.",
                    files={"in/values.txt": source}, max_steps=8,
                    tests=[f'assert read_file("total.txt") == {expected!r}', f'assert read_file("in/values.txt") == {source!r}'])
    terminal_policy = [
        action("list_dir", path="in"),
        action("read_file", path="in/values.txt"),
        action("run_python", code='total = 0\nfor line in read_file("in/values.txt").splitlines():\n'
                                  '    total = total + int(line)\nwrite_file("total.txt", str(total) + "\\n")'),
        action("read_file", path="total.txt"),
        action("finish", answer="sum ready"),
    ]
    reference = f"NR-{rng.randrange(100_000, 999_999)}"
    pages = [f"Page {i}. Shipment manifest carries an inventory table and local receipts. "
             f"Archive row {rng.randrange(10**9)} lists packing material.\n\n" for i in range(160)]
    pages[83] += f"Final manifest approval reference is {reference}. Retain this verified identifier.\n"
    document = dict(suite="long_doc_qa", id="document-approval", prompt="What is the final manifest approval reference?",
                    document="".join(pages), answer=reference, max_steps=5)
    task = make_task(document, document["id"])
    retrieved = task.suggested[0]
    if reference not in dict(task.files)[retrieved]:
        raise ValueError("the frozen top retrieved passage lost its evidence")
    text_policy = [action("read_file", path=retrieved), action("finish", answer=reference)]
    scripts = [dict(suite=row["suite"], id=row["id"], actions=actions)
               for row, actions in ((terminal, terminal_policy), (document, text_policy))]
    return (terminal, document), scripts


def prefix_check(snapshot, seed):
    engine = VerifiedByteSearch(snapshot, always_wake=True, no_episodic=True)
    failures, largest = [], 0.0
    for index in range(20):
        rng = random.Random(seed * 100 + index)
        prefix = rng.randbytes(7)
        a = engine.forecast_trace(b"Workspace", prefix + rng.randbytes(8))
        b = engine.forecast_trace(b"Workspace", prefix + rng.randbytes(8))
        short = engine.forecast_trace(b"Workspace", prefix)
        error = max(float((x[:len(short)] - short).abs().max()) for x in (a, b))
        largest = max(largest, error)
        if error:
            failures.append(index)
    return dict(probes=20, max_diff=largest, failures=failures)


def _working(directory, name):
    target = directory / name
    target.mkdir()
    return target


def seed_run(directory, seed, commit):
    directory.mkdir()
    geometry = scaling.Geometry(seed, 32, 32, 1, 1, 1, 1)
    core = scaling.model_for(geometry, "causal_attention_monarch", torch.device("cpu"))
    raw, exact = cli.snapshot_checks(scaling.build_unified(core, {scaling.STREAM: b"Offline workspace\n" * 8}),
                                     snapshot_quant="int8")
    snapshot, restored = directory / "native.pt", directory / "restored.pt"
    snapshot.write_bytes(raw)
    restored.write_bytes(NexusExpanseUnified.restore(raw).snapshot(snapshot_quant="int8"))
    (terminal, document), scripts = tier3_fixtures(seed)
    pack, policy, ledger = (directory / name for name in ("pack.jsonl", "script.jsonl", "ledger.jsonl"))
    legacy = [{**row, "max_bytes": 4} for row in iter_jsonl(LEGACY)]
    write_jsonl(pack, [*legacy, terminal, document])
    write_jsonl(policy, scripts)
    opts = ("eval-ladder", "--snapshot", snapshot, "--tasks-jsonl", pack, "--candidates", 2,
            "--agent-script-jsonl", policy, "--ledger-jsonl", ledger, "--self-monitor", "--always-wake", "--no-episodic")
    report = invoke(*opts)
    saved, = iter_jsonl(ledger)
    committed = {key: value for key, value in report.items() if key not in ("tasks", "unsupported")}
    ledger_valid = (saved == committed and saved["snapshot_sha256"] == digest(snapshot)
                    and saved["tasks_sha256"] == digest(pack) and saved["git_commit_sha"] == commit
                    and saved["agent_script_sha256"] == digest(policy))
    metrics = {suite: report["suites"][suite]["pass_at_1"] for suite in ("terminal_sandbox", "long_doc_qa")}

    security = _working(directory, "security")
    sentinel = directory / "sentinel.txt"
    sentinel.write_text("original")
    probes = []
    for path in ("../sentinel.txt", str(sentinel)):
        for tool, args in (("read_file", {}), ("write_file", {"text": "blocked"}), ("run_python", {})):
            probes.append(execute_tool(security, action(tool, path=path, **args)))
    no_network = execute_tool(security, action("run_python", code="import socket"))
    timed_out = execute_tool(security, action("run_python", code="while True:\n    pass"), timeout=0.15)
    blocked = sum(not result["ok"] for result in probes)

    looping = directory / "loop.jsonl"
    write_jsonl(looping, [action("list_dir")] * 5)
    loop_report = invoke("agent-run", "--snapshot", snapshot, "--task", "Inspect this empty workspace.",
                         "--workdir", security, "--max-steps", 5, "--seed", seed, "--self-monitor", "--script-jsonl", looping)
    scripted = directory / "agent.jsonl"
    write_jsonl(scripted, scripts[0]["actions"])
    replay = []
    native = []
    for index, input_snapshot in enumerate((snapshot, snapshot, restored)):
        dir_ = _working(directory, f"trial{index}")
        (dir_ / "in").mkdir()
        (dir_ / "in/values.txt").write_text(terminal["files"]["in/values.txt"])
        replay.append(invoke("agent-run", "--snapshot", input_snapshot, "--task", terminal["prompt"],
                             "--workdir", dir_, "--seed", seed, "--self-monitor", "--script-jsonl", scripted))
        native.append(invoke("agent-run", "--snapshot", input_snapshot, "--task", "Inspect this empty workspace.",
                             "--workdir", _working(directory, f"native{index}"), "--max-steps", 1, "--seed", seed))
    prefix = prefix_check(raw, seed)
    zero_donor = report["donor_forward_calls"] + loop_report["donor_forward_calls"] + sum(
        result["donor_forward_calls"] for result in replay + native)
    exact_int8 = exact["exact_state"] and exact["round_trip_probabilities"] == 0.0 and not any(exact["parity"].values())
    gates = dict(
        sandbox=(blocked == len(probes) and sentinel.read_text() == "original"
                 and no_network.get("error") == "sandbox_program_rejected"),
        timeout=timed_out.get("error") == "tool_timeout",
        replay=replay[0] == replay[1] == replay[2] and native[0] == native[1] == native[2] and exact_int8,
        tier3=all(value == 1.0 for value in metrics.values()),
        loop_guard=(loop_report["status"] == "loop_guard" and loop_report["steps"] == 2
                    and loop_report["alerts"][0]["kind"] == "repeated_tool_call"),
        ladder=(ledger_valid and set(report["tiers"]) == {"tier1", "tier2", "tier3"}
                and all(report["tiers"][name]["total"] > 0 for name in ("tier1", "tier2", "tier3"))),
        prefix=prefix["max_diff"] == 0.0,
        zero_donor=zero_donor == 0,
    )
    return dict(seed=seed, gates=gates, rejects=blocked, security_probes=len(probes),
                timeout=timed_out, denied_import=no_network, tier3_pass_at_1=metrics, ledger=saved,
                loop_guard=loop_report["alerts"], prefix=prefix, donor_forward_calls=zero_donor,
                exact_int8=exact, script_replay_sha256=hashlib.sha256(json.dumps(replay[0], sort_keys=True).encode()).hexdigest(),
                native_status=native[0]["status"],
                native_replay_sha256=hashlib.sha256(json.dumps(native[0], sort_keys=True).encode()).hexdigest())


def legacy_parity(directory):
    old = _working(directory, "base")
    data = directory / "base.tar"
    data.write_bytes(scaling.git("archive", BASE))
    with tarfile.open(data) as archive:
        archive.extractall(old, filter="data")
    snapshot = directory / "legacy.pt"
    snapshot.write_bytes(cli.default_model().snapshot(snapshot_quant="int8"))
    tasks = directory / "legacy.jsonl"
    write_jsonl(tasks, [{**row, "max_bytes": 4} for row in iter_jsonl(LEGACY)])
    # eval-ladder pins Git SHA, so compare the library result directly from each tree.
    program = ("import json,sys,torch; from pathlib import Path;"
               "from nexus_expanse.eval_ladder import load_pack,evaluate;"
               "from nexus_expanse.verified_search import VerifiedByteSearch;"
               "torch.set_num_threads(1);torch.use_deterministic_algorithms(True);"
               "e=VerifiedByteSearch(Path(sys.argv[1]).read_bytes(),always_wake=True,no_episodic=True);"
               "print(json.dumps(evaluate(e,load_pack(sys.argv[2]),candidates=2)))")
    values = [subprocess.check_output([sys.executable, "-c", program, str(snapshot), str(tasks)], cwd=root)
              for root in (old, ROOT)]
    return dict(exact=values[0] == values[1], release_sha256=hashlib.sha256(values[0]).hexdigest(),
                phase34_sha256=hashlib.sha256(values[1]).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    intent = out.with_suffix(".intent.json")
    head = scaling.git("rev-parse", "HEAD").decode().strip()
    if (out.is_relative_to(ROOT) or out.exists() or intent.exists() or scaling.git("status", "--porcelain")
            or scaling.git("rev-parse", "HEAD^").decode().strip() != BASE):
        parser.error("run from the clean Phase 34 preregistration commit with fresh external output")
    binding = dict(base=BASE, source_commit=head, source_tree=scaling.git("rev-parse", "HEAD^{tree}").decode().strip(),
                   prereg_sha256=digest(PREREG))
    atomic(intent, binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(dir=out.parent) as root:
        directory = Path(root)
        results = [seed_run(directory / str(seed), seed, head) for seed in SEEDS]
        parity = legacy_parity(directory)
    counts = {key: sum(result["gates"][key] for result in results) for key in results[0]["gates"]}
    verdict = "PASS" if all(value == 5 for value in counts.values()) and parity["exact"] else "FAIL"
    atomic(out, dict(verdict=verdict, binding=binding, passed_seeds=counts, seeds=results, prefix_seeds=100,
                     legacy_parity=parity, torch_version=str(torch.__version__), python_version=platform.python_version()))
    print(json.dumps(dict(verdict=verdict, passed_seeds=counts, file=str(out))))
    raise SystemExit(verdict != "PASS")


if __name__ == "__main__":
    main()
