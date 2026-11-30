"""Regression tests for the Phase 35 corpus and harvest CLI contracts."""

import hashlib
import json

import pytest

from benchmarks.phase34_bounded_agentic_runtime import write_jsonl
from nexus_expanse import cli
from nexus_expanse.corpus_firewall import exclusion_windows
from nexus_expanse.self_distill import load_harvest_tasks
from scripts import prepare_distill_corpus as packer


def test_packer_caps_eval_and_scans_only_the_requested_hub_rows(tmp_path, monkeypatch, capsys):
    scanned = []

    def hub_rows(dataset):
        assert dataset == "org/fixture"
        for i in range(5):
            scanned.append(i)
            yield dict(prompt=hashlib.sha256(bytes([i])).hexdigest(), answer=i)
        pytest.fail("the packer read past --max-rows")

    monkeypatch.setattr(packer, "hub_rows", hub_rows)
    out = tmp_path / "distill"
    packer.main(["--out-dir", str(out), "--hf-dataset", "org/fixture", "--size-mb", "0.001",
                 "--eval-cap-mb", "0.000068", "--max-rows", "5", "--seed", "42"])
    report = json.loads(capsys.readouterr().out)
    assert scanned == list(range(5))
    assert report["source"] == dict(hub="org/fixture", rows_scanned=5, sha256=None)
    assert report["files"]["stream-eval.bin"]["bytes"] == 68
    assert report["files"]["stream-train.bin"]["records"] == 4
    assert report["donor_forward_calls"] == 0


@pytest.mark.parametrize("flag", ["--eval-cap-mb", "--max-rows"])
def test_packer_rejects_nonpositive_limits(tmp_path, flag):
    out = tmp_path / "distill"
    with pytest.raises(SystemExit, match="2"):
        packer.main(["--out-dir", str(out), "--input-jsonl", str(tmp_path / "absent"), flag, "0"])
    assert not out.exists()


def test_exclusion_tracks_literal_chunks_and_decoded_references(tmp_path):
    path = tmp_path / "excluded.jsonl"
    reference = "reference with a long newline\nand a literal μ and a tab\tbelow"
    write_jsonl(path, [dict(question_id="x" * 65_505 + "literal-window-across-file-read-boundary",
                            prompt=reference)])
    source = path.read_bytes()
    windows, rows = exclusion_windows(path)
    assert b"literal-window" in source[65_520:65_552]
    assert source[65_520:65_552] in windows
    assert reference.encode()[:32] in windows
    assert rows == 1


def test_harvest_aliases_and_out_of_scope_suites(tmp_path):
    args = cli.parser().parse_args(["harvest-verified", "--snapshot", "frozen.pt",
                                   "--builtin-dev-suite", "--out-train-bin", "train.bin"])
    assert args.builtin_train_suite and args.out_bin.name == "train.bin"
    pack = tmp_path / "tasks.jsonl"
    write_jsonl(pack, [dict(suite="gpqa_diamond", id="question", prompt="Choose A", answer="A"),
                       dict(suite="gsm8k", id="sum", prompt="Add two and three", answer=5)])
    tasks = load_harvest_tasks(pack)
    assert [task.id for _, task in tasks.tasks] == ["sum"]
    assert tasks.unsupported == (dict(suite="gpqa_diamond", id="question", reason="suite outside the harvest graders"),)
