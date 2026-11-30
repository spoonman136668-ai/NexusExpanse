"""Offline policy, provenance, leakage and replay interface negative controls."""
import copy
import json
from pathlib import Path

import pytest

from benchmarks.phase39_replay_fixtures import histories
from nexus_expanse import cli, dream_replay as replay
from nexus_expanse.verified_search import ByteCandidate, SearchResult, Verification

SOURCE = "1" * 40
SNAPSHOT = "2" * 64


def train(rows, seed=5001):
    return replay.optimize(rows, replay_sha256=replay.sha(replay.canonical(rows)),
                           optimizer_source_sha=SOURCE, seed=seed)


def write_policy(path, policy):
    path.write_bytes(replay.canonical(policy) + b"\n")


def test_task_split_and_heldout_label_isolation():
    rows = histories(5001, SOURCE, SNAPSHOT, count=20)
    first = train(rows)
    groups = replay._groups(rows)
    train_ids, heldout_ids = replay.split_ids(groups, 5001)
    assert len(train_ids) == 12 and len(heldout_ids) == 8 and not set(train_ids) & set(heldout_ids)
    changed = copy.deepcopy(rows)
    for row in changed:
        if row["task_id"] in heldout_ids:
            for c in row["candidates"]:
                c["passed"] = not c["passed"]
    second = train(changed)
    assert first["config"] == second["config"] and first["train"] == second["train"]
    assert first["split"] == second["split"]
    assert first["heldout"] != second["heldout"]


def test_duplicate_and_missing_profile_fail_closed():
    rows = histories(5002, SOURCE, SNAPSHOT, count=10)
    with pytest.raises(ValueError, match="duplicate"):
        train(rows + [rows[0]])
    with pytest.raises(ValueError, match="default sampling"):
        train(rows[1:])
    wrong = copy.deepcopy(rows)
    wrong[1]["context_sha256"] = "3" * 64
    with pytest.raises(ValueError, match="matched sources"):
        train(wrong)


def test_unobserved_profile_cannot_be_simulated():
    rows = histories(5003, SOURCE, SNAPSHOT, count=10)
    groups = replay._groups(rows)
    ids, heldout = replay.split_ids(groups, 5001)
    config = dict(K=1, temperature=1.2, top_p=0.9, consistency_weight=0.0,
                  loop_penalty=0.0, repetition_penalty=0.0)
    with pytest.raises(ValueError, match="no counterfactual"):
        replay._stats(groups, heldout, config)


def test_policy_artifact_roundtrip_and_tamper(tmp_path):
    rows = histories(5004, SOURCE, SNAPSHOT, count=10)
    policy = train(rows)
    path = tmp_path / "policy.json"
    write_policy(path, policy)
    assert replay.load_policy(path)[0] == policy
    with pytest.raises(ValueError, match="synthetic"):
        replay.ReplayContext(source_sha=SOURCE, policy=path)
    policy["config"]["K"] = 63
    write_policy(path, policy)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replay.load_policy(path)


def test_no_label_access_in_selection():
    config = dict(K=2, temperature=0.7, top_p=0.9, consistency_weight=2.0,
                  loop_penalty=1.0, repetition_penalty=1.0)
    features = [dict(logprob=-1.0, bytes=12, consistency=-1, loop=True, repetition=0.5),
                dict(logprob=-8.0, bytes=12, consistency=1, loop=False, repetition=0.0)]
    assert replay.choose(features, config) == 1
    with pytest.raises(ValueError, match="label-free"):
        replay.choose([dict(**f, passed=True) for f in features], config)


def test_dream_cli_is_deterministic_and_no_overwrite(tmp_path, monkeypatch, capsys):
    rows = histories(5005, SOURCE, SNAPSHOT, count=12)
    log = tmp_path / "replay.jsonl"
    log.write_bytes(b"".join(replay.canonical(row) + b"\n" for row in rows))
    monkeypatch.setattr(cli.scaling, "git", lambda *args: (SOURCE + "\n").encode() if args[0] == "rev-parse" else b"")
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    for out in (first, second):
        cli.main(["dream-replay", "--replay-log", str(log), "--out-policy", str(out), "--seed", "5005"])
        assert json.loads(capsys.readouterr().out) == replay.load_policy(out)[0]
    assert first.read_bytes() == second.read_bytes()
    with pytest.raises(SystemExit):
        cli.main(["dream-replay", "--replay-log", str(log), "--out-policy", str(first)])


def test_replay_logging_and_policy_grade_order(tmp_path):
    class Engine:
        monitor_factory = None
        snapshot_sha256 = SNAPSHOT
        device = "cpu"
        always_wake = no_episodic = batch_candidates = True
        adapt = False
        engram = None
        engram_alpha = 0.35

        def run(self, prompt, verify, *, candidates, **kwargs):
            assert self.monitor_factory is not None
            raw = b"2\n"
            return SearchResult(tuple(ByteCandidate(raw, -1., verify(raw), 0.,
                                                      {"alerts": []}) for _ in range(candidates)), 0)

    calls = []
    def verify(raw):
        calls.append(raw)
        return Verification(True, 1, 1, None)

    engine = Engine()
    log = tmp_path / "trace.jsonl"
    ctx = replay.ReplayContext(source_sha=SOURCE, log=log, grading_sha="3" * 64)
    result = ctx.run(engine, b"1+1=", verify, candidates=2, max_bytes=8, stop_bytes=b"\n", seed=42, math_task=True)
    assert engine.monitor_factory is None and result.selected.verification.passed
    rows, digest = replay.read_log(log)
    assert len(rows) == 1 and rows[0]["trace_kind"] == "native"
    assert len(rows[0]["candidates"]) == 2 and all(c["passed"] for c in rows[0]["candidates"])
    assert digest == replay.sha(log.read_bytes())
    path = tmp_path / "policy.json"
    write_policy(path, train(histories(5005, SOURCE, SNAPSHOT, count=12)))
    ctx = replay.ReplayContext(source_sha=SOURCE, policy=path, allow_synthetic=True)
    calls.clear()
    result = ctx.run(engine, b"1+1=", verify, candidates=16, max_bytes=8, stop_bytes=b"\n", seed=42, math_task=True)
    assert len(calls) == 1 and result.selected.verification.passed
    assert len(result.candidates) == ctx.config["K"] and engine.monitor_factory is None
    engine.snapshot_sha256 = "4" * 64
    with pytest.raises(ValueError, match="no replay binding"):
        ctx.run(engine, b"1+1=", verify, candidates=16, max_bytes=8, stop_bytes=b"\n", seed=42)
