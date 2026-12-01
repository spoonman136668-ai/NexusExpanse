"""Regression tests for opt-in reference-blind byte repair."""

from contextlib import redirect_stdout
import io
import json

import pytest
import torch

from nexus_expanse import cli
from nexus_expanse.dream_replay import ReplayContext
from nexus_expanse.process_verifier import first_false_rhs
from nexus_expanse.verified_search import Verification, VerifiedByteSearch


@pytest.mark.parametrize(("source", "rhs", "replacement", "close"), [
    ("<<26*12=38>>", b"38", b"312", b">>"),
    ("Café: 513 - 487 = 2", b"2", b"26", b""),
    (r"$3 \cdot 7 = \boxed{19}$", b"19", b"21", b"}"),
    (r"$1/3 = \boxed{0.2}$", b"0.2", b"1/3", b"}"),
    ("2,000 + 500 = 2,400.", b"2,400", b"2500", b""),
])
def test_exact_rhs_byte_span(source, rhs, replacement, close):
    raw = source.encode()
    start = raw.rindex(rhs)
    assert first_false_rhs(raw) == (start, start + len(rhs), replacement, close)


@pytest.mark.parametrize("raw", [
    b"x = 20", b"x + 3 + 4 = 9", b"3 + 4 = 9x", b"3 + 4 = 9^2",
    b"2 ** 9999 = 3", b"1 / 0 = 0", b"1 +" * 14 + b"1 = 3",
    b"<<3+4=9", b"5+2=7", b"1 + 2 = 4,0", b"\xff",
])
def test_unpatchable_equations(raw):
    assert first_false_rhs(raw) is None


class ScriptedByteSearch(VerifiedByteSearch):
    """A prefix-dependent fixture supplying 256 byte probabilities to the real decoder."""

    def __init__(self, draft, *alternates):
        super().__init__(b"fixture", batch_candidates=False)
        self.paths = (draft, *alternates)
        self.forecast_calls = 0

    def _forecasts(self, prompt, tap=None):
        self.forecast_calls += 1
        prefix = b""
        while True:
            # Alternate paths become dominant only after intervention.
            byte = next((path[len(prefix)] for path in self.paths
                         if path.startswith(prefix) and len(path) > len(prefix)), ord("\n"))
            probs = torch.full((256,), 1e-12, dtype=torch.float64)
            probs[byte] = 1.0
            byte = yield probs / probs.sum()
            prefix += bytes([byte])


def test_caps_and_reference_order():
    bad = b"<think><<26*12=38>></think>38\n"
    partial = b"<think><<26*12=312>> <<2+2=5>></think>5\n"
    clean = b"<think><<26*12=312>> <<2+2=4>></think>4\n"
    for limit, expected in enumerate((bad, partial, clean)):
        engine = ScriptedByteSearch(bad, partial, clean)
        calls = []

        def verify(answer):
            assert engine.forecast_calls == 3 * (limit + 1)
            calls.append(answer)
            return Verification(answer == b"4", int(answer == b"4"), 1, None)

        # Use paths in their priority order for a deterministic two-repair continuation.
        result = engine.run(b"prompt", verify, candidates=3, max_bytes=100,
                            process_repair=True, max_repairs=limit)
        assert len(calls) == 1
        assert all(c.repairs_applied == limit and c.raw == expected for c in result.candidates)
        assert result.process["candidates"][0]["repairs_applied"] == limit


def test_byte_budget_and_symbolic_noop():
    for raw, limit in [(b"1*100=0\n", 8), (b"x = 20\n", 8)]:
        result = ScriptedByteSearch(raw).run(b"prompt", lambda _: Verification(False, 0, 1, None),
                                            candidates=1, max_bytes=limit, process_repair=True)
        assert result.selected.raw == raw
        assert result.selected.repairs_applied == 0
        assert len(result.selected.raw) <= limit
    almost = ScriptedByteSearch(b"1*100=0\n", b"1*100=100\n")
    result = almost.run(b"prompt", lambda _: Verification(False, 0, 1, None),
                        candidates=1, max_bytes=9, process_repair=True)
    assert result.selected.raw == b"1*100=100"
    assert result.selected.repairs_applied == 1
    with pytest.raises(ValueError, match="max_repairs"):
        almost.run(b"prompt", lambda _: None, process_repair=True, max_repairs=-1)


def test_cli_wiring_replay_and_harvest(tmp_path, monkeypatch):
    from contextlib import nullcontext

    snapshot = tmp_path / "model.pt"
    snapshot.write_bytes(b"fixture")
    pack = tmp_path / "tasks.jsonl"
    pack.write_text(json.dumps(dict(suite="gsm8k", id="one", prompt="What is 26*12?", answer=312)) + "\n")
    bad, good = (b"<think><<26*12=" + n + b">></think>\n" + n + b"\n" for n in (b"38", b"312"))
    engine = ScriptedByteSearch(bad, good)
    # A fixture monitor has no hidden state. The decoder still supplies actual bytes/probabilities.
    from nexus_expanse import self_monitor
    monkeypatch.setattr(self_monitor.HiddenTap, "attach", lambda self, model: nullcontext())
    monkeypatch.setattr(self_monitor.HiddenTap, "current", lambda self: None)
    monkeypatch.setattr(self_monitor, "DecodeMonitor", lambda: type("Monitor", (), {
        "observe": lambda *_: None, "report": lambda _: {"alerts": []}})())
    monkeypatch.setattr(cli, "VerifiedByteSearch", lambda *_args, **_kwargs: engine)

    def invoke(*args):
        output = io.StringIO()
        with redirect_stdout(output):
            cli.main(list(map(str, args)))
        return json.loads(output.getvalue())

    replay_log = tmp_path / "replay.jsonl"
    replay = ReplayContext(source_sha="a" * 40, log=replay_log, grading_sha="b" * 64)
    monkeypatch.setattr(cli, "replay_context", lambda *_args, **_kwargs: replay)
    common = ("--snapshot", snapshot, "--candidates", 2, "--process-repair")
    report = invoke("eval-ladder", "--tasks-jsonl", pack, *common)
    assert report["tasks"][0]["passed"] and report["tasks"][0]["process_verification"]["candidates"][0]["repairs_applied"] == 1
    report = invoke("harvest-verified", "--tasks-jsonl", pack, "--out-bin", tmp_path / "train.bin", *common)
    assert report["accepted"] == 1 and report["process_verification"][0]["candidates"][0]["repairs_applied"] == 1
    report = invoke("search-verified", "--prompt-text", "26*12=", "--verifier", "arithmetic", *common)
    assert report["verified"] and report["process_verification"]["candidates"][0]["repairs_applied"] == 1
    assert len(replay_log.read_text().splitlines()) == 3

    from nexus_expanse import dream_replay, staged_replay
    from test_phase39_dream_replay import staged_rows, train

    policy_path = tmp_path / "policy.json"
    policy = train(staged_rows(4))
    policy["snapshot_sha256s"] = [engine.snapshot_sha256]
    policy["config"] = staged_replay.policy(dream_replay.DEFAULT_PROFILE, [2, 4])
    del policy["payload_sha256"]
    policy["payload_sha256"] = dream_replay.sha(dream_replay.canonical(policy))
    policy_path.write_bytes(dream_replay.canonical(policy) + b"\n")
    policy_context = ReplayContext(source_sha="a" * 40, policy=policy_path, allow_synthetic=True)
    monkeypatch.setattr(cli, "replay_context", lambda *_args, **_kwargs: policy_context)
    report = invoke("eval-ladder", "--tasks-jsonl", pack, *common)
    process = report["tasks"][0]["process_verification"]
    assert report["tasks"][0]["passed"] and process["staged"]["drawn"] == 2
    assert [candidate["repairs_applied"] for candidate in process["candidates"]] == [1, 1]
