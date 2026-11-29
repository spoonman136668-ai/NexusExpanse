"""Offline qualification for the LiveBench-shaped adapter and distillation firewall."""

from datetime import date, datetime
import errno
import json
import os

import pytest
import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.dev_artifacts import digest
from benchmarks.phase25_official_livebench_adapter import (
    CONTAMINATED_ANSWER, CONTAMINATED_PROMPT, OVERLAP, RELEASE, distill_fixture, fixtures,
)
from nexus_expanse import cli
from nexus_expanse.livebench_eval import CATEGORIES, iter_jsonl, load_tasks_jsonl, suite_from_rows
from scripts import fetch_livebench_jsonl as fetcher
from scripts import prepare_distill_corpus as packer
from scripts.prepare_gpu_corpus import grams


@pytest.fixture(autouse=True)
def cpu_settings():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


def test_normalized_export_preserves_identity_dates_and_counts(tmp_path):
    sources, _, _ = fixtures()
    sources["coding"][1]["release_date"] = "2024-08-31T17:00:41Z"
    sources["math"][0]["livebench_release_date"] = "2025-04-25 00:00:00"
    path = tmp_path / "questions.jsonl"
    receipt = fetcher.write_export(path, sources, release=RELEASE, revisions={"math":"a"*40})
    assert receipt["sha256"] == digest(path)
    assert receipt["rows"] == 12 and receipt["rows_by_release"] == {RELEASE:12}
    assert receipt["sources"]["math"] == dict(repo="livebench/math", split="test", revision="a"*40)
    rows = {row["question_id"]:row for row in iter_jsonl(path)}
    assert rows["1"]["livebench_release_date"] == RELEASE
    opaque = rows["opaque-code"]
    assert "private_test_cases" not in opaque and opaque["solution"] == CONTAMINATED_ANSWER
    assert opaque["release_date"] == "2024-08-31" and "livebench_removal_date" not in opaque
    with pytest.raises(FileExistsError):
        fetcher.write_export(path, sources, release=RELEASE)
    assert digest(path) == receipt["sha256"]
    assert json.loads(path.with_suffix(".jsonl.manifest.json").read_bytes()) == receipt


class TimestampLike:
    def isoformat(self):
        return "2024-06-24T23:30:00.123456789-05:00"


@pytest.mark.parametrize("value", [
    "2024-06-24", "2024-06-24T00:00:00", "2024-06-24 00:00:00", "2024-06-24T00:00:00Z",
    "2024-06-24T23:30:00-05:00", date(2024, 6, 24), datetime(2024, 6, 24), TimestampLike(),
])
def test_iso_date_accepts_live_timestamp_forms(value):
    assert fetcher.iso_date(value) == "2024-06-24"


@pytest.mark.parametrize("value", [None, "", " \t\r\n"])
def test_normalize_row_omits_blank_optional_dates(value):
    row = dict(question_id="dates", turns=["Question"], livebench_release_date="2024-06-24T00:00:00Z",
               livebench_removal_date=value, release_date=value)
    normalized = fetcher.normalize_row("math", row)
    assert normalized["livebench_release_date"] == "2024-06-24"
    assert "livebench_removal_date" not in normalized and "release_date" not in normalized
    with pytest.raises(ValueError):
        fetcher.normalize_row("math", {**row, "livebench_release_date": value})


@pytest.mark.parametrize("value", ["not-a-date", "2024-13-45", "2024-06-24T25:00:00", "2024-06-24garbage"])
def test_normalize_row_rejects_malformed_dates(value):
    row = dict(question_id="dates", turns=["Question"], livebench_release_date="2024-06-24",
               livebench_removal_date=value)
    with pytest.raises(ValueError):
        fetcher.normalize_row("math", row)


@pytest.mark.parametrize("year", [2023, "2023", 1900, "2100"])
def test_export_preserves_year_only_release_metadata(tmp_path, year):
    sources, _, _ = fixtures()
    sources["math"][0].update(release_date=year, livebench_release_date=datetime(2024, 6, 24))
    path = tmp_path / "year.jsonl"
    receipt = fetcher.write_export(path, sources, release="2024-06-24")
    row, = iter_jsonl(path)
    assert row["release_date"] == str(year)
    assert row["livebench_release_date"] == "2024-06-24"
    assert receipt["rows_by_release"] == {"2024-06-24": 1}


@pytest.mark.parametrize("field,value", [
    ("release_date", "not-a-date"), ("release_date", "2024-13-45"),
    ("release_date", 1899), ("release_date", "2101"), ("release_date", 2023.0),
    ("release_date", True), ("release_date", "20٢٣"),
    ("livebench_release_date", 2023), ("livebench_removal_date", "2023"),
])
def test_normalize_row_limits_years_to_valid_release_metadata(field, value):
    row = dict(question_id="dates", turns=["Question"], livebench_release_date="2024-06-24")
    row[field] = value
    with pytest.raises(ValueError):
        fetcher.normalize_row("math", row)


def test_export_filters_release_and_refuses_duplicate_ids(tmp_path):
    sources, _, _ = fixtures()
    sources["math"][0]["livebench_release_date"] = "2025-05-30"
    path = tmp_path / "dated.jsonl"
    receipt = fetcher.write_export(path, sources, release=RELEASE)
    assert receipt["rows"] == 11 and receipt["rows_by_category"]["math"] == 1
    sources["reasoning"][0]["question_id"] = "safe-code"
    duplicate = tmp_path / "duplicate.jsonl"
    with pytest.raises(ValueError, match="duplicate LiveBench question ID"):
        fetcher.write_export(duplicate, sources)
    assert not duplicate.exists() and not duplicate.with_suffix(".jsonl.manifest.json").exists()


def test_official_fixtures_grade_all_five_categories_and_report_uncovered_tasks(tmp_path):
    path = tmp_path / "livebench.jsonl"
    sources, valid, invalid = fixtures()
    fetcher.write_export(path, sources)
    suite = load_tasks_jsonl(path, allow_think=True)
    legacy = [task for task in suite.tasks if task.id in valid]
    assert {task.category for task in legacy} == set(CATEGORIES)
    assert len(legacy) == 7
    for task in legacy:
        assert task.verify(valid[task.id]).passed and not task.verify(invalid[task.id]).passed
        unclosed = task.verify(b"<think>stray work")
        assert not unclosed.passed and unclosed.error == "unterminated think block"
    assert {row["question_id"] for row in suite.unsupported} == {"opaque-code", "join"}
    assert all(row["reason"] and row["task"] and row["livebench_release_date"] == RELEASE for row in suite.unsupported)
    unwrapped = load_tasks_jsonl(path)
    assert not unwrapped.tasks[0].verify(b"<think>never closed\n48").passed


def test_instruction_arguments_cover_boundaries_and_unknown_clauses():
    row = dict(question_id="boundaries", category="instruction_following", task="paraphrase",
               livebench_release_date=RELEASE, turns=["Write a short response."],
               instruction_id_list=["length_constraints:number_words", "keywords:forbidden_words"],
               kwargs=[dict(num_words=3, relation="less than"), dict(forbidden_words=["ash"])])
    task, = suite_from_rows([row]).tasks
    assert task.verify(b"ASHEN oak").passed
    assert not task.verify(b"ash oak").passed
    assert not task.verify(b"oak, cedar, pine").passed
    row["kwargs"][0]["unsupported_extra"] = True
    suite = suite_from_rows([row])
    assert not suite.tasks and "length_constraints:number_words" in suite.unsupported[0]["reason"]


def test_official_json_indexed_table_and_delimited_release_format():
    indexed = dict(question_id="indexed", category="data_analysis", task="tablereformat",
                   turns=["Please convert the Input Table from csv format to json format."],
                   ground_truth='{"69":{"score":0.125,"name":"pear"}}', livebench_release_date="2024-06-24")
    task, = suite_from_rows([indexed], allow_think=True).tasks
    assert task.verify(b'<think>convert a single row</think>\n```json\n{"69":{"score":0.125,"name":"pear"}}\n```').passed
    assert not task.verify(b'{"69":{"score":"0.125","name":"pear"}}').passed


def test_pack_filters_prompts_and_answers_including_uncovered_rows_and_publishes_fuse(tmp_path, monkeypatch):
    excluded, source, out = (tmp_path / name for name in ("livebench.jsonl","input.jsonl","output"))
    fetcher.write_export(excluded, fixtures()[0])
    distill_fixture(source)

    def no_hard_links(*args):
        raise OSError(errno.EPERM, "FUSE without hard links")

    monkeypatch.setattr(os, "link", no_hard_links)
    receipt = packer.prepare(out, input_jsonl=source, exclude_jsonl=excluded, size_bytes=8_000, seed=2501)
    fit, held = ((out / f"stream-{split}.bin").read_bytes() for split in ("train", "eval"))
    blocked, rows = packer.exclusion_windows(excluded)
    assert rows == 12 and receipt["rejected"]["contaminated"] == 2
    assert not set(grams(fit)).intersection(grams(held))
    assert not blocked.intersection(grams(fit)) and not blocked.intersection(grams(held))
    assert receipt["shared_32_byte_windows"] == OVERLAP
    assert CONTAMINATED_PROMPT.encode() not in fit+held and CONTAMINATED_ANSWER.encode() not in fit+held
    assert b"<think>" in fit+held and set(p.name for p in out.iterdir()) == {
        "stream-train.bin", "stream-eval.bin", "distill_manifest.json"}
    assert receipt == json.loads((out / "distill_manifest.json").read_bytes())
    assert receipt == packer.prepare(tmp_path / "second", input_jsonl=source, exclude_jsonl=excluded,
                                     size_bytes=8_000, seed=2501)


def test_custom_distill_fields_and_hard_failure_when_every_record_is_contaminated(tmp_path, capsys):
    source = tmp_path / "input.jsonl"
    rows = [{"question":name, "work":f"<think>derive value {i}</think>", "target":i}
            for i, name in enumerate(("First prompt.", "Second prompt.", "Third prompt."))]
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    out = tmp_path / "custom"
    packer.main(["--out-dir", str(out), "--input-jsonl", str(source), "--prompt-field", "question",
                 "--think-field", "work", "--answer-field", "target", "--size-mb", "0.008"])
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["fields"] == dict(prompt="question", think="work", answer="target")
    assert manifest["shared_32_byte_windows"] == {"train_eval":0}
    excluded = tmp_path / "excluded.jsonl"
    excluded.write_text(json.dumps({"turns":[CONTAMINATED_PROMPT]}), encoding="utf-8")
    source.write_text(json.dumps({"prompt":CONTAMINATED_PROMPT,"answer":"reject this"}), encoding="utf-8")
    failed = tmp_path / "failed"
    with pytest.raises(ValueError, match="could not form two"):
        packer.prepare(failed, input_jsonl=source, exclude_jsonl=excluded)
    assert not failed.exists()


def test_pack_checks_windows_across_document_joins(tmp_path):
    source, excluded = tmp_path / "input.jsonl", tmp_path / "excluded.jsonl"
    distill_fixture(source)
    initial = tmp_path / "initial"
    packer.prepare(initial, input_jsonl=source, seed=2501)
    train = (initial / "stream-train.bin").read_bytes()
    boundary = train.index(b"\n\n") + 2
    overlap = train[boundary-16:boundary+16].decode()
    assert all(overlap.encode() not in packer.pack_record(row, ("prompt", "reasoning", "answer"))
               for row in iter_jsonl(source))
    excluded.write_text(json.dumps({"turns":[overlap]}), encoding="utf-8")
    out = tmp_path / "filtered"
    manifest = packer.prepare(out, input_jsonl=source, exclude_jsonl=excluded, seed=2501)
    assert manifest["rejected"]["contaminated"] == 0 and manifest["shared_32_byte_windows"] == OVERLAP
    assert all(overlap.encode() not in (out / name).read_bytes() for name in manifest["files"])


def test_packed_distill_records_train_and_eval_from_native_snapshot(tmp_path, monkeypatch, capsys):
    source, questions, output = (tmp_path / name for name in ("input.jsonl","questions.jsonl","pack"))
    fetcher.write_export(questions, fixtures()[0])
    distill_fixture(source)
    packer.prepare(output, input_jsonl=source, exclude_jsonl=questions)
    original = scaling.git
    monkeypatch.setattr(scaling, "git", lambda *args: b"" if args[0] == "status" else original(*args))
    start, end = tmp_path / "source.pt", tmp_path / "trained.pt"
    start.write_bytes(cli.default_model().snapshot(snapshot_quant="int8"))

    def run(*argv):
        cli.main(list(map(str, argv)))
        return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")][-1]

    export = run("train", "--init-snapshot", start, "--train-file", output / "stream-train.bin",
                 "--eval-file", output / "stream-eval.bin", "--directory", tmp_path / "training",
                 "--device", "cpu", "--epochs", 1, "--steps-per-epoch", 1, "--batch-per-domain", 1,
                 "--eval-blocks", 1, "--save-snapshot", end, "--snapshot-quant", "int8")
    assert export["init_snapshot_sha256"] == digest(start) and export["round_trip_probabilities"] == 0
    assert export["exact_state"] and not any(export["parity"].values())
    result = run("eval-livebench", "--tasks-jsonl", questions, "--snapshot", end, "--snapshot-sha256", digest(end),
                 "--device", "cpu", "--allow-think", "--no-episodic", "--always-wake", "--max-bytes", 4, "--candidates", 1)
    assert result["graded_categories"] == 5 and len(result["tasks"]) == 10 and len(result["unsupported"]) == 2
    assert result["donor_forward_calls"] == export["donor_forward_calls"] == 0
