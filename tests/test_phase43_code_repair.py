"""Public-only repair, caps, and safe checker regressions."""

import json
import textwrap

import pytest
import torch

from nexus_expanse.code_repair import PublicPython, run
from nexus_expanse.verified_search import VerifiedByteSearch, make_verifier

PROMPT = b'def f(x):\n    """Double x.\n    >>> f(3)\n    6\n    """\n'
WRONG = b"\n    y = x + 2\n    return y\n\n"
RIGHT = b"\n    y = x * 2\n    return y\n\n"
UNSAFE = (b"\n    import os\n    return x\n\n", b'\n    return open("file")\n\n',
          b"\n    while True:\n        x = x\n\n")
GET_POSITIVE_PROMPT = b'''

def get_positive(l: list):
    """Return only positive numbers in the list.
    >>> get_positive([-1, 2, -4, 5, 6])
    [2, 5, 6]
    >>> get_positive([5, 3, -5, 2, -3, 3, 9, 0, 123, 1, -10])
    [5, 3, 2, 3, 9, 123, 1]
    """
'''
GET_POSITIVE_BODY = """positive_numbers = []
for num in l:
    if num > 0:
        positive_numbers.append(num)
return positive_numbers"""


class ScriptedCodeSearch(VerifiedByteSearch):
    def __init__(self, initial, repairs=()):
        super().__init__(b"fixture", batch_candidates=False)
        self.initial, self.repairs = initial, iter(repairs)
        self.calls = []

    def _proposal(self, prompt, length, stop_bytes, temperature, top_p, generator,
                  *, allow_think=False, monitor=None):
        self.calls.append((prompt, length, temperature))
        if monitor is not None:
            monitor.observe(ord(" "), torch.full((256,), 1/256), None)
        repaired = b"Previous attempt failed" in prompt
        return (next(self.repairs) if repaired else self.initial)[:length], -1.0


def options(**settings):
    return dict(candidates=3, max_bytes=128, stop_bytes=b"\n\n",
                temperature=0.7, top_p=0.9, seed=42, max_code_repairs=2) | settings


def test_doctests_only_extract_bounded_literal_pairs():
    extra = b'''def f(x: int) -> int:
    """
    >>> bad(0)
    0
    >>> f(open('x'))
    2
    >>> f(3)
    1 + 5
    >>> f(x=3)
    6
    >>> f(3)
    6
    >>> f(5)
    10
    """
'''
    assert PublicPython(extra).cases == (([3], 6), ([5], 10))
    assert PublicPython(extra).signature[0] == "def f(x):"


@pytest.mark.parametrize("exported", [False, True])
@pytest.mark.parametrize("indent, preamble", [("", b""), ("    ", b""), ("    ", b"\n\n")])
def test_humaneval_30_body_passes_without_repair(exported, indent, preamble):
    from scripts.fetch_eval_ladder_jsonl import _human_prompt

    prompt = GET_POSITIVE_PROMPT
    if exported:
        prompt = _human_prompt(prompt.decode(), "get_positive").encode()
    body = textwrap.indent(GET_POSITIVE_BODY, indent).encode()
    raw = preamble + body + b"\n\n"
    public = PublicPython(prompt)
    cases = [dict(args=[[-1, 0, 7, 3]], expected=[7, 3])]
    assert make_verifier("python_fn", public.verifier_prompt.encode(), cases)(raw).passed
    engine = ScriptedCodeSearch(raw)
    result = run(engine, prompt, public.bind_hidden(lambda: cases), **options(candidates=1, max_bytes=256))
    assert result.process["public_doctests_checked"] == 2
    assert public(raw).passed_tests == 2
    assert result.process["code_repairs_applied"] == 0
    assert result.selected.verification.passed and result.selected.raw == raw


@pytest.mark.parametrize("rejected", [b"return (", b"if False:\n    break\nreturn x * 2", *UNSAFE[:2]])
def test_rejected_repair_cannot_outrank_executable_doctest_mismatch(rejected, monkeypatch):
    def proposal(self, prompt, *_args, **_kwargs):
        return (rejected, -1.0) if b"Previous attempt failed" in prompt else (WRONG, -100.0)

    monkeypatch.setattr(ScriptedCodeSearch, "_proposal", proposal)
    result = run(ScriptedCodeSearch(WRONG), PROMPT, lambda _: pytest.fail("hidden grading was attempted"),
                 **options(max_code_repairs=1))
    assert result.process["code_repairs_applied"] == 1
    assert result.selected.raw == WRONG
    assert result.selected.verification.error == "Python result did not match the tests"


def test_hidden_test_loading_cannot_influence_selection():
    receipts = []
    for expected in (10, 14):
        vehicle = ScriptedCodeSearch(WRONG, [RIGHT])
        checker = PublicPython(PROMPT)
        calls = []

        def load():
            assert len(vehicle.calls) == 4
            calls.append(True)
            return [{"args": [5], "expected": expected}]

        result = run(vehicle, PROMPT, checker.bind_hidden(load), **options())
        assert calls == [True]
        assert result.selected.verification.passed is (expected == 10)
        assert result.selected.raw == RIGHT
        receipts.append((result.process, vehicle.calls))
    assert receipts[0] == receipts[1]
    assert receipts[0][0]["public_doctests_checked"] == 1


@pytest.mark.parametrize("raw", UNSAFE)
def test_unsafe_initial_and_repair(raw):
    engine = ScriptedCodeSearch(raw, [raw, RIGHT])
    public = PublicPython(PROMPT)
    assert not public(raw).passed
    assert not PublicPython(b"def f(x):\n")(raw).passed
    result = run(engine, PROMPT, public.bind_hidden(lambda: [{"args": [4], "expected": 8}]), **options())
    assert result.selected.raw == RIGHT and result.selected.verification.passed
    assert result.process["code_repairs_applied"] == 2


def test_byte_cap_and_repair_cap():
    failed_bytes = len(WRONG)
    attempts = ScriptedCodeSearch(WRONG, [WRONG])
    result = run(attempts, PROMPT, lambda _: pytest.fail("failed public candidate was graded"),
                 **options(max_bytes=failed_bytes + 7))
    assert result.process["code_repairs_applied"] == 1
    assert attempts.calls[-1][1:] == (7, 0)
    disabled = ScriptedCodeSearch(WRONG)
    result = run(disabled, PROMPT, lambda _: pytest.fail("failed public candidate was graded"),
                 **options(max_code_repairs=0))
    assert result.process["code_repairs_applied"] == 0
    assert len(disabled.calls) == 3


def test_cli_entrypoints_and_public_only_replay(tmp_path, monkeypatch, capsys):
    from nexus_expanse import cli
    from nexus_expanse.dream_replay import ReplayContext

    model = tmp_path / "model.pt"
    model.write_bytes(b"fixture")
    pack = tmp_path / "tasks.jsonl"
    cases = [{"args": [7], "expected": 14}]
    pack.write_text(json.dumps(dict(suite="humaneval", id="double", prompt=PROMPT.decode(), tests=cases)) + "\n")
    log = tmp_path / "replay.jsonl"
    context = ReplayContext(source_sha="a"*40, log=log, grading_sha="b"*64)
    monkeypatch.setattr(cli, "replay_context", lambda *args, **kwargs: context)
    monkeypatch.setattr(cli, "VerifiedByteSearch", lambda *args, **kwargs: ScriptedCodeSearch(WRONG, [b"\n" + RIGHT]))
    common = ["--snapshot", str(model), "--candidates", "3", "--code-repair"]
    cli.main(["search-verified", "--prompt-text", PROMPT.decode(), "--verifier", "python_fn",
              "--tests-json", json.dumps(cases), *common])
    result = json.loads(capsys.readouterr().out)
    assert result["verified"] and result["code_repair"]["code_repairs_applied"] == 1
    cli.main(["eval-ladder", "--tasks-jsonl", str(pack), *common])
    result = json.loads(capsys.readouterr().out)
    assert result["tasks"][0]["passed"] and result["tasks"][0]["code_repair"]["public_doctests_checked"] == 1
    cli.main(["harvest-verified", "--tasks-jsonl", str(pack), "--out-bin", str(tmp_path / "out.bin"), *common])
    result = json.loads(capsys.readouterr().out)
    assert result["accepted"] == 1 and result["code_repair"][0]["code_repairs_applied"] == 1
    for line in log.read_text().splitlines():
        row = json.loads(line)
        assert [c["passed"] for c in row["candidates"]] == [False, False, False]
        assert [c["passed"] for c in row["repair_attempts"]] == [True]


def test_code_repair_replay_trains_and_matches_live_staged_policy(tmp_path, monkeypatch, capsys):
    from nexus_expanse import cli, dream_replay

    model = tmp_path / "model.pt"
    model.write_bytes(b"fixture")
    pack = tmp_path / "tasks.jsonl"
    log = tmp_path / "replay.jsonl"
    policy = tmp_path / "policy.json"
    source = "a" * 40
    monkeypatch.setattr(cli.scaling, "git", lambda *args: (source + "\n").encode() if args[0] == "rev-parse" else b"")
    tasks = [dict(suite="humaneval", id=str(i), prompt=f"# {i}\n" + PROMPT.decode(),
                  tests=[dict(args=[7], expected=14)]) for i in range(9)]
    pack.write_text("".join(json.dumps(task) + "\n" for task in tasks))

    class Engine(ScriptedCodeSearch):
        def __init__(self, *_args, **_kwargs):
            super().__init__(RIGHT)
            self.attempts = {}

        def _proposal(self, prompt, *args, **kwargs):
            task = int(prompt.splitlines()[0][2:])
            needed = task % 3
            if b"Previous attempt failed" in prompt:
                attempts = self.attempts.get(task, 0) + 1
                self.attempts[task] = attempts
                self.repairs = iter([RIGHT if attempts == needed else WRONG])
            self.initial = WRONG if needed else RIGHT
            return super()._proposal(prompt, *args, **kwargs)

    monkeypatch.setattr(cli, "VerifiedByteSearch", Engine)
    ladder = ["eval-ladder", "--snapshot", str(model), "--candidates", "8", "--code-repair",
              "--tasks-jsonl", str(pack)]
    cli.main([*ladder, "--replay-log", str(log)])
    recorded = json.loads(capsys.readouterr().out)
    rows, _ = dream_replay.read_log(log)
    assert {len(row["candidates"]) for row in rows} == {8}
    assert {len(row["repair_attempts"]) for row in rows} == {0, 1, 2}
    assert recorded["decoded_bytes"] == sum(c["bytes"] for row in rows
                                           for c in row["candidates"] + row["repair_attempts"])
    cli.main(["dream-replay", "--replay-log", str(log), "--out-policy", str(policy)])
    trained = json.loads(capsys.readouterr().out)
    assert trained["config"]["K"] == 8 and trained["config"]["waves"][0] < 8
    cli.main([*ladder, "--search-policy", str(policy)])
    live = json.loads(capsys.readouterr().out)
    assert live["donor_forward_calls"] == recorded["donor_forward_calls"] == 0
    assert live["decoded_bytes"] == sum(trained[split]["policy"]["decoded_bytes"]
                                        for split in ("train", "heldout"))
    assert all(task["passed"] for task in live["tasks"])
    assert [task["selected_hex"] for task in live["tasks"]] == [task["selected_hex"] for task in recorded["tasks"]]


def test_staged_policy_stops_on_public_success(tmp_path):
    from nexus_expanse import dream_replay, staged_replay
    from test_phase39_dream_replay import staged_rows, train

    engine = ScriptedCodeSearch(RIGHT)
    artifact = train(staged_rows(4))
    artifact["snapshot_sha256s"] = [engine.snapshot_sha256]
    artifact["config"] = staged_replay.policy(dream_replay.DEFAULT_PROFILE, [2, 4])
    del artifact["payload_sha256"]
    artifact["payload_sha256"] = dream_replay.sha(dream_replay.canonical(artifact))
    path = tmp_path / "policy.json"
    path.write_bytes(dream_replay.canonical(artifact) + b"\n")
    context = dream_replay.ReplayContext(source_sha="a" * 40, policy=path, allow_synthetic=True)
    checked = []

    def load():
        assert len(engine.calls) == 2
        checked.append(True)
        return [{"args": [8], "expected": 16}]

    result = context.run(engine, PROMPT, PublicPython(PROMPT).bind_hidden(load),
                         verifier_kind="python_fn", code_repair=True, **options())
    assert checked == [True] and result.selected.verification.passed
    assert result.process["code_repairs_applied"] == 0
