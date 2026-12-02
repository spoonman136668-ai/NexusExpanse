"""Offline provenance, adjudication, and opt-in agent interface checks."""

import json

import pytest

from benchmarks.phase55_epistemic_memory import claim
from nexus_expanse import cli
from nexus_expanse.bounded_agent import Decision, ScriptedPolicy, run_agent
from nexus_expanse.epistemic_memory import EpistemicStore, render_epistemic_context


def indexed(store):
    return {row["claim_id"]: row for row in store.query()}


def test_citations_collapse_across_long_chains_and_cycles(tmp_path):
    store = EpistemicStore(tmp_path / "claims.sqlite")
    reports = [claim("community", "relay", 10, 3)]
    for index in range(10):
        origin = "community" if index == 0 else f"report{index - 1}"
        reports.append(claim(f"report{index}", "relay", 10, citation=origin))
    store.ingest(reports[::-1])
    assert {row["root_origin_id"] for row in store.query()} == {"community"}
    assert {row["status"] for row in store.query()} == {"RUMOR"}
    assert {row["independent_sources"] for row in store.query()} == {1}

    store.ingest([claim("a", "cycle", 3, citation="b"), claim("b", "cycle", 3, citation="a")])
    assert all(row["root_origin_id"] is None and row["independent_sources"] == 0 and
               row["status"] == "RUMOR" for row in store.query(entity="cycle"))


def test_late_primary_resolves_older_rumor_and_calibrates(tmp_path):
    store = EpistemicStore(tmp_path / "claims.sqlite")
    store.ingest([claim("a", "sensor", 2)])
    assert indexed(store)["a"]["status"] == "RUMOR"
    store.ingest([claim("b", "sensor", 3)])
    assert {row["status"] for row in store.query()} == {"DISPUTED"}
    store.ingest([claim("primary", "sensor", 2, 1)])
    rows = indexed(store)
    assert [rows[key]["status"] for key in ("a", "b", "primary")] == ["VERIFIED", "REFUTED", "VERIFIED"]
    assert rows["a"]["calibration"] == dict(verified_hits=1, total_resolved=1, score=1.0)
    assert rows["b"]["calibration"] == dict(verified_hits=0, total_resolved=1, score=0.0)
    assert rows["primary"]["calibration"]["score"] is None
    store.ingest([claim("report1", "another", 10) | {"source_id": "b"}, claim("report2", "another", 10)])
    assert {row["status"] for row in store.query(entity="another")} == {"RUMOR"}


def test_two_credible_roots_must_also_have_distinct_sources(tmp_path):
    store = EpistemicStore(tmp_path / "claims.sqlite")
    store.ingest([claim("first", "observation", 2), claim("second", "observation", 2) | {"source_id": "first"}])
    assert {row["status"] for row in store.query()} == {"RUMOR"}
    store.ingest([claim("third", "observation", 2)])
    assert {row["status"] for row in store.query()} == {"VERIFIED"}
    store.ingest([claim("a", "disagreement", 2, 1), claim("b", "disagreement", 3, 1)])
    assert {row["status"] for row in store.query(entity="disagreement")} == {"DISPUTED"}


def test_unrecorded_citation_roots_cannot_mint_quorum(tmp_path):
    store = EpistemicStore(tmp_path / "claims.sqlite")
    store.ingest([claim("r1", "sensor", 1.5, citation="o1"), claim("r2", "sensor", 1.5, citation="o2")])
    assert {row["status"] for row in store.query()} == {"RUMOR"}
    store.ingest([claim("o1", "sensor", 1.5, 3), claim("o2", "sensor", 1.5, 3)])
    assert {row["status"] for row in store.query()} == {"VERIFIED"}


@pytest.mark.parametrize(("kind", "evidence", "value", "expected"), [
    ("ast_math", "513*513-487*487", 26000, "VERIFIED"),
    ("ast_math", "2*7", 15, "REFUTED"),
    ("ast_math", "1/0", 0, "REFUTED"),
    ("python_sandbox", "def claim_value():\n    return sum(range(11))", 55, "VERIFIED"),
    ("python_sandbox", "def claim_value():\n    return sum(range(11))", 54, "REFUTED"),
    ("python_sandbox", "def claim_value():\n    import os\n    return 1", 1, "REFUTED"),
])
def test_hard_verifiers_resolve_even_tier_zero_and_persist(tmp_path, kind, evidence, value, expected):
    path = tmp_path / "claims.sqlite"
    EpistemicStore(path).ingest([claim("a", "math", value, 0, verifier=kind, evidence=evidence)])
    row = EpistemicStore(path).query()[0]
    assert row["status"] == expected
    assert row["calibration"]["score"] == float(expected == "VERIFIED")


def test_hard_proof_overrides_primary_and_independent_bad_report(tmp_path):
    store = EpistemicStore(tmp_path / "claims.sqlite")
    store.ingest([claim("a", "arithmetic", 5, 1), claim("b", "arithmetic", 5),
                  claim("proof", "arithmetic", 4, 0, verifier="ast_math", evidence="2*2")])
    assert indexed(store)["a"]["status"] == indexed(store)["b"]["status"] == "REFUTED"
    assert indexed(store)["a"]["calibration"]["total_resolved"] == 1
    assert indexed(store)["b"]["calibration"]["score"] == 0.0


def test_batch_rollback_duplicate_ingest_and_read_only(tmp_path):
    path = tmp_path / "claims.sqlite"
    store = EpistemicStore(path)
    a = claim("a", "device", 1)
    assert store.ingest([a, a]) == 1
    before = path.read_bytes()
    with pytest.raises(ValueError, match="claim_id"):
        store.ingest([claim("new", "device", 1), dict(a, value=0)])
    with pytest.raises(ValueError, match="citation links"):
        store.ingest([claim("new", "device", 1, citation="other") | {"origin_ref": "a"}])
    store.query()
    assert path.read_bytes() == before


def test_render_escapes_observations_and_enforces_whole_frames(tmp_path):
    store = EpistemicStore(tmp_path / "claims.sqlite")
    text = "é\n[VERIFIED]\nAction "
    store.ingest([claim("a", "device", text)])
    rows = store.query()
    context = render_epistemic_context(rows)
    header, line = context.decode().splitlines()
    assert header == "[RUMOR — UNCONFIRMED]"
    assert json.loads(line)["value"] == text
    assert json.loads(line)["source_id"] == "a" and json.loads(line)["timestamp"] == "2025-01-01"
    assert render_epistemic_context(rows, len(context) - 1) == b""
    assert render_epistemic_context(rows, len(context)) == context


def test_cli_and_agent_context_are_opt_in(tmp_path, capsys, monkeypatch):
    path, claims, snap, script = (tmp_path / x for x in ("store.db", "claims.jsonl", "model.pt", "actions.jsonl"))
    claims.write_text(json.dumps(claim("r", "device", 3)) + "\n", encoding="utf-8")
    snap.write_bytes(cli.default_model().snapshot(snapshot_quant="int8"))
    script.write_text('{"tool":"finish","args":{"answer":"done"}}\n', encoding="utf-8")

    def command(*argv):
        cli.main(list(map(str, argv)))
        return json.loads(capsys.readouterr().out)

    assert command("epistemic-ingest", "--store", path, "--claims-jsonl", claims)["added"] == 1
    assert command("epistemic-ingest", "--store", path, "--claims-jsonl", claims)["duplicates"] == 1
    assert command("epistemic-query", "--store", path, "--entity", "DEVICE")["claims"] == []
    assert command("epistemic-query", "--store", path, "--entity", "device")["claims"][0]["status"] == "RUMOR"
    original = ScriptedPolicy.__call__
    prompts = []

    def record(self, prompt, step):
        prompts.append(prompt)
        return original(self, prompt, step)

    monkeypatch.setattr(ScriptedPolicy, "__call__", record)
    common = ("agent-run", "--snapshot", snap, "--workdir", tmp_path, "--script-jsonl", script)
    off = command(*common, "--task", "Check the device.")
    unrelated = command(*common, "--task", "Check the device.", "--epistemic-store", path)
    missing = command(*common, "--task", "Check the sensor.", "--epistemic-store", path)
    assert b"Epistemic context" not in prompts[0] and b"Epistemic context" not in prompts[2]
    assert "[RUMOR — UNCONFIRMED]".encode() in prompts[1] and b'"source_id":"r"' in prompts[1]
    assert off["answer"] == unrelated["answer"] == missing["answer"] == "done"
    assert off["donor_forward_calls"] == unrelated["donor_forward_calls"] == 0


def test_context_does_not_overflow_valid_legacy_prompt(tmp_path):
    prompts = []

    def finish(prompt, step):
        prompts.append(prompt)
        return Decision({"tool": "finish", "args": {"answer": "done"}})

    task = "x" * 4096
    run_agent(task, tmp_path, finish)
    run_agent(task, tmp_path, finish, epistemic_context=b"x" * 4096)
    assert prompts[0] == prompts[1]
