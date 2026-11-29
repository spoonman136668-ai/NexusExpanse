"""Offline differential and contract tests for bounded workspace agents."""

import hashlib
import json
from pathlib import PureWindowsPath
from types import SimpleNamespace

import pytest
import torch

from benchmarks.phase34_bounded_agentic_runtime import action, tier3_fixtures, write_jsonl
from nexus_expanse import cli
from nexus_expanse.agent_sandbox import execute_tool
from nexus_expanse.agentic_eval import evaluate_task, make_task
from nexus_expanse.bounded_agent import Decision, MAX_PROMPT_BYTES, ScriptedPolicy, SearchPolicy, run_agent
from nexus_expanse.eval_ladder import _short_answer, pack_from_rows


@pytest.fixture(autouse=True)
def cpu_settings():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


@pytest.fixture
def archive(tmp_path):
    snapshot = tmp_path / "model.pt"
    snapshot.write_bytes(cli.default_model().snapshot(snapshot_quant="int8"))
    return snapshot


def invoke(capsys, *argv):
    cli.main(list(map(str, argv)))
    return json.loads(capsys.readouterr().out)


def test_path_jail_rejects_parent_absolute_symlink_hardlinks_and_special_files(tmp_path):
    import os

    root = tmp_path / "root"
    root.mkdir()
    target = tmp_path / "outside.txt"
    target.write_text("unchanged")
    (root / "link").symlink_to(target)
    os.link(target, root / "hard")
    (root / "dir").symlink_to(tmp_path, target_is_directory=True)
    os.mkfifo(root / "fifo")
    for path in ("../outside.txt", str(target), "link", "hard", "dir/outside.txt", "fifo", "C:\\outside.txt"):
        assert not execute_tool(root, action("read_file", path=path))["ok"], path
        assert not execute_tool(root, action("write_file", path=path, text="wrong"))["ok"], path
    assert target.read_text() == "unchanged"
    assert not execute_tool(root, action("list_dir", path="dir"))["ok"]
    assert execute_tool(root, action("list_dir"))["entries"] == ["hard"]


def test_path_jail_rejects_windows_and_posix_traversal_at_validation(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    sentinel = tmp_path / "outside.txt"
    sentinel.write_text("unchanged")
    attempts = (
        "../outside.txt", str(sentinel), ".. /outside.txt", ".../outside.txt",
        r"..\outside.txt", r"C:\Windows\outside.txt", "C:/Windows/outside.txt", "C:outside.txt",
        r"\Windows\outside.txt", r"\\server\share\outside.txt", "//server/share/outside.txt",
        PureWindowsPath(r"..\outside.txt"), PureWindowsPath(r"C:\Windows\outside.txt"),
    )
    for path in attempts:
        for tool, args in (("read_file", {}), ("write_file", {"text": "wrong"}), ("run_python", {}), ("list_dir", {})):
            result = execute_tool(root, action(tool, path=path, **args))
            assert result == dict(ok=False, error="invalid_tool_arguments"), (tool, path)
    assert sentinel.read_text() == "unchanged"
    assert list(root.iterdir()) == []


def test_workspace_tools_python_assertions_and_hard_timeout(tmp_path):
    write = execute_tool(tmp_path, action("write_file", path="source.txt", text="7\n-2\n13\n"))
    assert write == dict(ok=True, bytes_written=8)
    program = 'total = 0\nfor n in read_file("source.txt").splitlines():\n    total = total + int(n)\n'
    code = program + 'write_file("total.txt", str(total))\nprint(total)'
    assert execute_tool(tmp_path, action("run_python", code=code))["stdout"] == "18\n"
    assert execute_tool(tmp_path, action("read_file", path="total.txt", offset=1))["text"] == "8"
    assert execute_tool(tmp_path, action("run_python", code='assert read_file("total.txt") == "18"'),
                        grading=True)["assertions"] == 1
    assert not execute_tool(tmp_path, action("run_python", code='write_file("total.txt", "0")'), grading=True)["ok"]
    assert (tmp_path / "total.txt").read_text() == "18"
    assert execute_tool(tmp_path, action("write_file", path="report.py", text="assert 2 + 3 == 5\nprint(5)"))["ok"]
    assert execute_tool(tmp_path, action("run_python", path="report.py"))["stdout"] == "5\n"
    assert execute_tool(tmp_path, action("run_python", code="while True:\n    pass"), timeout=0.15)["error"] == "tool_timeout"
    for code in ("import socket", 'open("/outside")', 'read_file("../outside")', 'print("x" * 1000000)'):
        assert not execute_tool(tmp_path, action("run_python", code=code))["ok"]


def test_belief_window_and_loop_signals_are_bounded(tmp_path):
    class Loop:
        def __init__(self):
            self.prompts = []

        def __call__(self, prompt, step):
            self.prompts.append(prompt)
            return Decision(action("list_dir"))

    unlimited = Loop()
    result = run_agent("Inspect the directory.", tmp_path, unlimited, max_steps=12)
    assert result["status"] == "step_limit" and len(unlimited.prompts) == 12
    assert all(len(prompt) <= MAX_PROMPT_BYTES for prompt in unlimited.prompts)
    assert all(len(json.loads(prompt.split(b"Belief JSON ")[1].split(b"\nAction ")[0])["recent"]) <= 2
               for prompt in unlimited.prompts)
    watched = run_agent("Inspect the directory.", tmp_path, Loop(), max_steps=12, self_monitor=True)
    assert watched["status"] == "loop_guard" and watched["steps"] == 2 and watched["turns"] == 3
    assert watched["alerts"] == [dict(kind="repeated_tool_call", step=3, tool="list_dir", count=3)]

    def collapse(prompt, step):
        return Decision(action("write_file", path="test.txt", text="must stay absent"),
                        dict(alerts=[dict(kind="joint_hidden_entropy_collapse")]))

    assert run_agent("Write a file.", tmp_path, collapse, self_monitor=True)["status"] == "loop_guard"
    assert not (tmp_path / "test.txt").exists()
    invalid = run_agent("Test invalid actions.", tmp_path, lambda *_: Decision(None), max_steps=7)
    assert invalid["status"] == "invalid_action" and invalid["steps"] == 2


def test_model_policy_verifies_only_tool_shape_and_reports_native_telemetry():
    class Engine:
        def run(self, prompt, verify, **options):
            assert prompt.startswith(b"prompt")
            assert options["candidates"] == 4 and options["seed"] == 4501 + 64
            accepted = b'{"tool":"finish","args":{"answer":"any value"}}\n'
            assert verify(accepted).passed
            assert not verify(b'{"tool":"read_file","args":{"path":"../z"}}').passed
            assert not verify(b'{"tool":"finish","tool":"finish","args":{"answer":"any value"}}').passed
            result = SimpleNamespace(raw=accepted, monitor=dict(alerts=[]))
            return SimpleNamespace(selected=result, donor_forward_calls=0, candidates=[result])

    decision = SearchPolicy(Engine(), candidates=4, seed=4501)(b"prompt", 1)
    assert decision.action == action("finish", answer="any value")
    assert decision.decoded_bytes > 0 and decision.donor_forward_calls == 0


def test_agent_cli_script_replays_and_keeps_out_of_workspace(archive, tmp_path, capsys):
    script = tmp_path / "actions.jsonl"
    write_jsonl(script, [action("write_file", path="note.txt", text="observed"), action("read_file", path="note.txt"),
                         action("finish", answer="completed")])
    receipts = []
    for index in range(2):
        work = tmp_path / str(index)
        work.mkdir()
        receipts.append(invoke(capsys, "agent-run", "--snapshot", archive, "--task", "Save and read a note.",
                               "--workdir", work, "--script-jsonl", script, "--self-monitor"))
    assert receipts[0] == receipts[1]
    result = receipts[0]
    assert result["status"] == "finished" and result["steps"] == 3 and result["policy"] == "scripted"
    assert result["script_sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()
    assert not (tmp_path / "note.txt").exists()


def test_tier3_exact_grading_requires_final_state_or_exact_answer():
    (terminal, document), scripts = tier3_fixtures(4501)
    for row, script in zip((terminal, document), scripts, strict=True):
        task = make_task(row, row["id"])
        result = evaluate_task(task, ScriptedPolicy(script["actions"]), normalize=_short_answer)
        assert result["passed"] and result["trial_count"] == 1 and result["mode"] == "pass_at_1"
        fail = evaluate_task(task, ScriptedPolicy([action("finish", answer="incorrect")]), normalize=_short_answer)
        assert not fail["passed"]
    row = {**terminal, "files": {"../blocked": "outside"}}
    with pytest.raises(ValueError, match="workspace path"):
        pack_from_rows([row])
    row = {**terminal, "files": {"a": "collision", "a/b": "cannot create"}}
    with pytest.raises(ValueError, match="overlap"):
        pack_from_rows([row])


def test_mixed_ladder_records_tiers_and_pins_script_without_changing_legacy_shape(archive, tmp_path, capsys):
    (terminal, document), scripts = tier3_fixtures(4502)
    legacy = [dict(suite="gsm8k", id="number", prompt="2+3=", answer="5", max_bytes=2),
              dict(suite="gpqa_diamond", id="choice", prompt="Answer A.", answer="A", max_bytes=2)]
    pack, script, ledger = (tmp_path / name for name in ("pack.jsonl", "scripts.jsonl", "ledger.jsonl"))
    write_jsonl(pack, legacy)
    old = invoke(capsys, "eval-ladder", "--snapshot", archive, "--tasks-jsonl", pack)
    assert set(old["tiers"]) == {"tier1", "tier2"} and "agent_policy" not in old
    write_jsonl(pack, [*legacy, terminal, document])
    write_jsonl(script, scripts)
    report = invoke(capsys, "eval-ladder", "--snapshot", archive, "--tasks-jsonl", pack,
                    "--agent-script-jsonl", script, "--ledger-jsonl", ledger, "--candidates", 2)
    assert report["tiers"]["tier3"]["passed"] == report["tiers"]["tier3"]["total"] == 2
    assert set(report["tiers"]) == {"tier1", "tier2", "tier3"}
    assert report["agent_policy"] == "scripted" and report["donor_forward_calls"] == 0
    saved = json.loads(ledger.read_text())
    assert saved == {k: v for k, v in report.items() if k not in ("tasks", "unsupported")}
    assert saved["agent_script_sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()
    assert all(len(saved[key]) == n for key, n in (
        ("snapshot_sha256", 64), ("tasks_sha256", 64), ("git_commit_sha", 40)))


def test_chunking_preserves_utf8_and_retrieval_is_deterministic():
    ask = "What is quarterly override?"
    row = dict(suite="long_doc_qa", prompt=ask, answer="on",
               document="中" * 255 + "\nQuarterly override is on.\n" + "é" * 440)
    first, second = (make_task(row, "unicode") for _ in range(2))
    assert first == second
    assert "override is on" in dict(first.files)[first.suggested[0]]
    assert all(len(text.encode("utf-8")) <= 768 for _, text in first.files)
