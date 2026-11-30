"""Regression tests for the Phase 35 corpus and harvest CLI contracts."""

import hashlib
import json

import pytest

from benchmarks.phase34_bounded_agentic_runtime import write_jsonl
from nexus_expanse import cli
from nexus_expanse.corpus_firewall import exclusion_windows
from nexus_expanse.self_distill import load_harvest_tasks
from scripts import prepare_distill_corpus as packer
from scripts.prepare_gpu_corpus import grams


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


def test_packer_skips_and_counts_malformed_hub_rows(tmp_path, monkeypatch, capsys):
    good = [dict(query=hashlib.sha256(bytes([i])).hexdigest(), response=f"Result {i}")
            for i in range(6)]
    invalid = [None, {}, dict(query="", response="answer"), dict(query="question", response=" \n\t"),
               dict(query="question", response=None), dict(query=" \t", response="answer"),
               dict(query="question")]
    exclusion = tmp_path / "held.jsonl"
    write_jsonl(exclusion, [dict(prompt="excluded prompt with a distinctive sequence 0123456789abcdef")])
    excluded = dict(query=json.loads(exclusion.read_bytes())["prompt"], response="Excluded answer")
    rows = [good[0], *invalid[:3], *good[1:4], *invalid[3:], *good[4:], excluded]
    def hub_rows(dataset):
        yield from rows if dataset == "org/mixed" else good

    monkeypatch.setattr(packer, "hub_rows", hub_rows)

    outputs = []
    for name, source in (("mixed", "org/mixed"), ("clean", "org/clean")):
        out = tmp_path / name
        packer.main(["--out-dir", str(out), "--hf-dataset", source, "--prompt-field", "query",
                     "--answer-field", "response", "--exclude-jsonl", str(exclusion), "--seed", "331"])
        report = json.loads(capsys.readouterr().out)
        assert json.loads((out / "distill_manifest.json").read_bytes()) == report
        train, evaluation = [(out / f"stream-{split}.bin").read_bytes() for split in ("train", "eval")]
        assert train and evaluation
        blocked, _ = exclusion_windows(exclusion)
        assert not set(grams(train)).intersection(grams(evaluation))
        assert not blocked.intersection(grams(train)) and not blocked.intersection(grams(evaluation))
        assert report["shared_32_byte_windows"] == dict(train_eval=0, train_excluded=0, eval_excluded=0)
        assert report["donor_forward_calls"] == 0
        outputs.append((report, train, evaluation))

    mixed, clean = outputs
    assert mixed[0]["source"]["rows_scanned"] == len(rows)
    assert mixed[0]["rejected"]["malformed"] == len(invalid)
    assert mixed[0]["rejected"]["contaminated"] == 1
    assert clean[0]["rejected"]["malformed"] == 0
    assert mixed[1:] == clean[1:]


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
