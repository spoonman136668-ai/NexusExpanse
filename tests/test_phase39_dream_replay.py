"""Offline policy, provenance, leakage and replay interface negative controls."""
import copy
from fractions import Fraction
import json
from pathlib import Path

import pytest

from benchmarks.phase39_replay_fixtures import histories
from nexus_expanse import cli, dream_replay as replay
from nexus_expanse.verified_search import ByteCandidate, SearchResult, Verification

SOURCE = "1" * 40
SNAPSHOT = "2" * 64


def train(rows, seed=5001, **options):
    return replay.optimize(rows, replay_sha256=replay.sha(replay.canonical(rows)),
                           optimizer_source_sha=SOURCE, seed=seed, **options)


def write_policy(path, policy):
    path.write_bytes(replay.canonical(policy) + b"\n")


@pytest.mark.parametrize("objective", ["accuracy_first", "efficiency"])
def test_task_split_and_heldout_label_isolation(objective):
    rows = histories(5001, SOURCE, SNAPSHOT, count=20)
    first = train(rows, objective=objective)
    groups = replay._groups(rows)
    train_ids, heldout_ids = replay.split_ids(groups, 5001)
    assert len(train_ids) == 12 and len(heldout_ids) == 8 and not set(train_ids) & set(heldout_ids)
    changed = copy.deepcopy(rows)
    for row in changed:
        if row["task_id"] in heldout_ids:
            for c in row["candidates"]:
                c["passed"] = not c["passed"]
    second = train(changed, objective=objective)
    assert first["config"] == second["config"] and first["train"] == second["train"]
    assert first["split"] == second["split"]
    assert first["heldout"] != second["heldout"]


def test_accuracy_floor_rejects_the_goodhart_policy():
    rows = [row for row in histories(11, SOURCE, SNAPSHOT, count=10)
            if replay._profile(row) == replay.DEFAULT_PROFILE]
    train_ids, _ = replay.split_ids(replay._groups(rows), 5001)
    easy = set(train_ids[:3])
    for row in rows:
        row["baseline_index"] = 1
        row["candidates"] = [
            dict(logprob=score, bytes=cost, consistency=0, loop=False, repetition=0.0, passed=passed)
            for score, cost, passed in [(-1.0, 1, row["task_id"] in easy), (0.0, 9, True),
                                         (-12.0, 50, False), (-12.0, 50, False)]
        ]
    default = train(rows)
    efficient = train(rows, objective="efficiency")
    assert default["config"]["K"] == 2
    assert default["train"]["policy"]["accuracy"] == default["train"]["default"]["accuracy"] == 1.0
    assert default["train"]["policy"]["decoded_bytes"] == 60 < default["train"]["default"]["decoded_bytes"]
    assert efficient["config"]["K"] == 1 and efficient["train"]["policy"]["accuracy"] == 0.5
    assert train(rows, max_accuracy_drop=0.49)["config"] == default["config"]
    assert train(rows, max_accuracy_drop=0.5)["config"] == efficient["config"]


@pytest.mark.parametrize(("floor", "first", "second"), [
    (0.8, (8, 10, 8, "a"), (10, 11, 1, "a")),
    (0.8, (10, 10, 8, "a"), (9, 10, 1, "a")),
    (0.8, (9, 10, 1, "b"), (9, 10, 2, "a")),
    (0.8, (9, 10, 2, "a"), (9, 10, 2, "b")),
    (0.9, (8, 100, 4, "b"), (7, 10, 1, "a")),
])
def test_accuracy_policy_tie_order_and_floor_fallback(floor, first, second):
    def key(candidate):
        correct, cost, budget, profile = candidate
        return replay._accuracy_first_key(dict(passed=correct, total=10, decoded_bytes=cost),
                                          Fraction(str(floor)), dict(K=budget), profile)
    assert key(first) < key(second)


@pytest.mark.parametrize("drop", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_accuracy_drop_is_rejected(drop):
    with pytest.raises(ValueError, match="maximum accuracy drop"):
        train([], max_accuracy_drop=drop)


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
    efficiency = tmp_path / "efficiency.json"
    cli.main(["dream-replay", "--replay-log", str(log), "--out-policy", str(efficiency),
              "--seed", "5005", "--objective", "efficiency", "--max-accuracy-drop", "0.5"])
    assert replay.load_policy(efficiency)[0] == replay.optimize(
        rows, replay_sha256=replay.sha(log.read_bytes()), optimizer_source_sha=SOURCE, seed=5005,
        objective="efficiency",
    )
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
