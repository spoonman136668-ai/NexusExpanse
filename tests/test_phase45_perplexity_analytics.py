"""Phase 45 byte math, routing, grader truth tables and public export controls."""

import json
from types import SimpleNamespace

import pytest

from nexus_expanse import analytics_proxy, cli, perplexity
from nexus_expanse.corpus_firewall import load_exclusions
from nexus_expanse.eval_ladder import load_pack, pack_from_rows
from nexus_expanse.specialist_bank import pack_bank
from scripts import fetch_eval_ladder_jsonl as fetcher


def test_uniform_exact_byte_math_and_scoring_order():
    class Uniform:
        def reset_context(self):
            self.seen = bytearray()

        def prefill(self, prompt, *, adapt):
            assert not adapt
            self.seen.extend(prompt)
            return SimpleNamespace(mixed=[1/256] * 256)

        def step(self, byte, *, adapt):
            assert not adapt
            self.seen.append(byte)
            return SimpleNamespace(mixed=[1/256] * 256)

    model = Uniform()
    row = perplexity.ByteRatings("bytes", "math", b"\xff", b"\x80\x00\xff")
    loss = perplexity.log_loss(model, row)
    assert model.seen == b"\xff\x80\x00"
    report = perplexity.metrics(loss, 3)
    assert loss == 24 and report["bpb"] == 8 and report["byte_ppl"] == 256
    assert report["eq_4b_token_ppl"] == 2**32
    non_uniform = perplexity.metrics(7, 3)
    assert non_uniform["byte_ppl"] == 2**non_uniform["bpb"]
    assert non_uniform["eq_4b_token_ppl"] == 2**(4*non_uniform["bpb"])
    assert perplexity.metrics(float("inf"), 1)["bpb"] == "Infinity"


def test_cli_int8_routing_ledger_and_builtin(tmp_path, capsys):
    raw = cli.default_model().snapshot(snapshot_quant="int8")
    snapshot = tmp_path / "int8.pt"
    snapshot.write_bytes(raw)
    bank = tmp_path / "bank.json"
    pack_bank(bank, [f"math={snapshot}", f"coding={snapshot}"], default="math")
    ledger = tmp_path / "scoreboard.jsonl"

    def call(*options):
        cli.main(["eval-perplexity", "--ledger-jsonl", str(ledger), *options])
        return json.loads(capsys.readouterr().out)

    flat = call("--snapshot", str(snapshot))
    for mode in ("explicit", "prompt_bpb"):
        bank_row = call("--specialist-bank", str(bank), "--route-mode", mode)
        assert bank_row["overall"] == flat["overall"] and bank_row["domains"] == flat["domains"]
        assert bank_row["pack_sha256"] == flat["pack_sha256"] and bank_row["donor_forward_calls"] == 0
        assert bank_row["routing"] == call("--specialist-bank", str(bank), "--route-mode", mode)["routing"]
    assert set(flat["domains"]) == set(perplexity.DOMAINS)
    assert flat["schema"] == "nexus-eval-perplexity-v1"
    lines = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert len(lines) == 5 and lines[0] == flat


def test_pack_hex_overlap_across_prompt_boundary(tmp_path):
    pack = tmp_path / "pack.jsonl"
    protected = bytes(range(128, 160))
    pack.write_text(json.dumps(dict(domain="science", prompt_hex=protected[:17].hex(),
                                   continuation_hex=protected[17:].hex())) + "\n")
    reference = tmp_path / "reference.jsonl"
    reference.write_text(json.dumps(dict(prompt_hex=protected.hex())) + "\n")
    blocked, _ = load_exclusions([reference])
    with pytest.raises(ValueError, match="32-byte"):
        perplexity.load_pack(pack, blocked=blocked)
    rows, _ = perplexity.load_pack(pack)
    assert rows[0].prompt + rows[0].continuation == protected


@pytest.mark.parametrize("category", tuple(analytics_proxy.FIXTURES))
def test_analytics_truth_table(category):
    pack = pack_from_rows([row for row in analytics_proxy.rows() if row["category"] == category])
    (suite, task), = pack.tasks
    fixture = analytics_proxy.FIXTURES[category]
    assert suite == task.mode == "data_analytics_proxy" and task.category == category
    assert task.verify(json.dumps(fixture.expected).encode()).passed
    for bad in (json.dumps(fixture.trap).encode(), b'{"answer":true}', b'{"answer":9999}',
                b'{"answer":1,"answer":1}', b'{"answer":1} and another claim', b'null'):
        assert not task.verify(bad).passed


def test_gdpval_export_excludes_overlap_without_grading(tmp_path):
    tag = "known protected training text " * 3
    ref = tmp_path / "protected.jsonl"
    ref.write_text(json.dumps(dict(prompt=tag)) + "\n")
    common = dict(sector="Engineering", occupation="Analyst", reference_files=["source.xlsx"],
                  deliverable_files=["example.pdf"], rubric_json='{"criteria":["accuracy"]}')
    sources = {"gdpval_public": [dict(common, task_id="exclude", prompt=tag),
                                 dict(common, task_id="keep", prompt="Compare the charts in the workbook.")]}
    out = tmp_path / "pack.jsonl"
    receipt = fetcher.write_export(out, sources, per_suite=1, gdpval_only=True, exclude_jsonl=[ref])
    row = json.loads(out.read_text())
    assert row["id"] == "keep" and row["mode"] == "external_rubric"
    assert row["reference_files"] == ["source.xlsx"] and row["rubric_json"] == common["rubric_json"]
    assert row["revision"] == fetcher.GDPVAL.revision and receipt["gdpval_shared_32_byte_windows"] == 0
    assert receipt["filtered"]["gdpval_overlap"] == 1
    pack = load_pack(out)
    assert not pack.tasks and pack.unsupported[0]["mode"] == "external_rubric"
