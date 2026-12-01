"""Public-only repair, caps, and safe checker regressions."""

import json

import pytest
import torch

from nexus_expanse.code_repair import PublicPython, run
from nexus_expanse.verified_search import VerifiedByteSearch

PROMPT = b'def f(x):\n    """Double x.\n    >>> f(3)\n    6\n    """\n'
WRONG = b"\n    y = x + 2\n    return y\n\n"
RIGHT = b"\n    y = x * 2\n    return y\n\n"
UNSAFE = (b"\n    import os\n    return x\n\n", b'\n    return open("file")\n\n',
          b"\n    while True:\n        x = x\n\n")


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
    monkeypatch.setattr(cli, "VerifiedByteSearch", lambda *args, **kwargs: ScriptedCodeSearch(WRONG, [RIGHT]))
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
    assert all([c["passed"] for c in json.loads(row)["candidates"]] == [False, False, False, True]
               for row in log.read_text().splitlines())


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
