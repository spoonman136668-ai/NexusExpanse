"""Offline qualification for ladder grading, Hub export, decode and exclusion."""

import hashlib
import json
import random
import re
import sys
from types import SimpleNamespace

import pytest
import torch

from benchmarks import phase30_eval_ladder as gate
from benchmarks.dev_artifacts import digest
from benchmarks.phase25_official_livebench_adapter import fixtures as livebench_fixtures
from nexus_expanse import cli
from nexus_expanse.eval_ladder import SUITES, load_pack, pack_from_rows
from nexus_expanse.kv_cache import CandidateKVCache
from nexus_expanse.livebench_eval import iter_jsonl
from scripts import fetch_eval_ladder_jsonl as fetcher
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


def hub_rows():
    livebench, _, _ = livebench_fixtures()
    inputs = {f"livebench/{category}": rows for category, rows in livebench.items()}
    inputs.update(
        gsm8k=[dict(question=f"How many ultramarine disks were catalogued in archive {i}?",
                    answer=f"The detailed synthetic arithmetic verification gives {i}.\n#### {i}") for i in range(7)],
        math500=[dict(unique_id=f"math-{i}", problem=f"Use invented coordinates to compute demonstration {i}.",
                      answer=str(i), solution=f"The long problem derivation for case {i} uses matched coordinates.")
                 for i in range(7)],
        humaneval=[dict(task_id=f"HumanEval/{i}", entry_point=f"test_add_{i}",
                        prompt=f'def test_add_{i}(x: int) -> int:\n    """Return the input plus synthetic offset {i}."""\n',
                        canonical_solution=f"    return x + {i}\n",
                        test=f"def check(candidate):\n    assert candidate(30) == {30+i}\n    assert candidate(-1) == {i-1}\n")
                   for i in range(7)],
        gpqa_diamond=[{"Record ID": f"gpqa-{i}", "Question": f"Which rare label denotes synthetic marker {i}?",
                       "Correct Answer": f"the multicolored laboratory counters for variant {i}",
                       "Incorrect Answer 1": f"the gold coated iron laboratory blocks for trial {i}",
                       "Incorrect Answer 2": f"the long string of ornamental glass beads in lab {i}",
                       "Incorrect Answer 3": f"the hollow nickel cones in setup {i}",
                       "Explanation": f"Only the sample marked with stripe pattern {i} qualifies."} for i in range(7)],
        hle_diamond_text=[dict(id=f"hle-{i}", question=f"Recall the famous synthetic marker for location {i}.",
                               image="", answer="C" if i % 2 else "copper vessel",
                               answer_type="multipleChoice" if i % 2 else "exactMatch",
                               rationale=f"The long rationale for synthetic puzzle {i} uses no visual information.")
                          for i in range(9)],
    )
    inputs["hle_diamond_text"].extend([
        dict(inputs["hle_diamond_text"][0], id="image-str", image="data:image/png;base64,opaque"),
        dict(inputs["hle_diamond_text"][0], id="image-preview", image_preview={"path": "local"}),
    ])
    return inputs


def test_frozen_grader_truth_table_and_scratchpad():
    pack, checks = gate.truth_table()
    assert set(suite for suite, _ in pack.tasks) == set(SUITES)
    assert not pack.unsupported
    assert len(checks) == 36
    for check in checks:
        assert check["actual"] == check["expected"], check
    task = next(task for suite, task in load_pack(gate.FIXTURE, allow_think=True).tasks if suite == "gsm8k")
    assert task.verify(b"<think>add the counters</think>\nFinal answer: 1234").passed
    assert not task.verify(b"<think>1234").passed


def test_malformed_and_uncovered_rows_are_distinguished():
    with pytest.raises(ValueError, match="duplicate"):
        pack_from_rows([{"suite": "gsm8k", "id": 1}, {"suite": "gsm8k", "id": "1"}])
    with pytest.raises(ValueError, match="known suite"):
        pack_from_rows([{"suite": "other", "id": "x"}])
    pack = pack_from_rows([{"suite": "humaneval", "id": "x", "prompt": "def x(a):", "tests": []},
                           {"suite": "hle_diamond_text", "id": "x", "prompt": "Name it.", "answer": "x",
                            "answer_type": "judge_required"}])
    assert not pack.tasks
    assert {item["suite"] for item in pack.unsupported} == {"humaneval", "hle_diamond_text"}


def test_hub_cli_is_seeded_revision_pinned_and_filters_media(tmp_path, monkeypatch, capsys):
    sources = hub_rows()
    lookups = {(src.repo, src.config): (key, src) for key, src in fetcher.SOURCES.items()}

    def load_dataset(repo, config, *, split, streaming, revision, columns=None):
        key, source = lookups[repo, config]
        assert streaming and split == source.split and revision == source.revision
        assert re.fullmatch("[0-9a-f]{40}", revision)
        assert tuple(columns or ()) == source.columns
        return iter(sources[key])

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    first, second = tmp_path / "ladder.jsonl", tmp_path / "reversed.jsonl"
    fetcher.main(["--out", str(first), "--per-suite", "5", "--seed", "30"])
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["rows"] == 30 and manifest["sha256"] == digest(first)
    assert manifest["filtered"] == {"multimodal": 2}
    assert manifest["suites"]["hle_diamond_text"]["strata"] == {"multiple_choice": 3, "short_answer": 2}
    assert manifest["suites"]["livebench"]["strata"] == dict.fromkeys(livebench_fixtures()[0], 1)
    assert json.loads(first.with_suffix(".jsonl.manifest.json").read_bytes()) == manifest

    for rows in sources.values():
        rows.reverse()
    fetcher.main(["--out", str(second), "--per-suite", "5", "--seed", "30"])
    assert first.read_bytes() == second.read_bytes()
    fetcher.write_export(tmp_path / "new-seed.jsonl", sources, per_suite=5, seed=31)
    assert first.read_bytes() != (tmp_path / "new-seed.jsonl").read_bytes()

    rows = list(iter_jsonl(first))
    assert all(row["id"] not in ("image-str", "image-preview") for row in rows if row["suite"] == "hle_diamond_text")
    for row in rows:
        if row["suite"] == "gpqa_diamond":
            assert row["choices"][ord(row["answer"]) - ord("A")].startswith("the multicolored")
        if row["suite"] == "humaneval":
            (_, task), = pack_from_rows([row]).tasks
            assert task.verify(row["solution"].encode()).passed
    assert not fetcher._check_cases("def check(candidate):\n    assert candidate(0) == 1\n    assert len(candidate(2)) == 3")
    assert not fetcher._check_cases("def check(candidate):\n    assert candidate(0) == 1\ncheck(print)")
    with pytest.raises(ValueError, match="only"):
        fetcher.write_export(tmp_path / "unavailable.jsonl", sources, per_suite=50)


def test_skip_gated_exports_public_suites_without_authentication(tmp_path, monkeypatch, capsys):
    sources = hub_rows()
    lookups = {(src.repo, src.config): key for key, src in fetcher.SOURCES.items()}
    loaded = []

    def load_dataset(repo, config, **kwargs):
        key = lookups[repo, config]
        loaded.append(key)
        if key in fetcher.GATED_SUITES:
            raise PermissionError("gated dataset requires authentication")
        return iter(sources[key])

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    out = tmp_path / "public.jsonl"
    args = ["--per-suite", "5"]
    fetcher.main(["--out", str(out), *args, "--skip-gated"])
    manifest = json.loads(capsys.readouterr().out)
    public = {"gsm8k", "math500", "humaneval", "livebench"}
    assert set(manifest["suites"]) == {row["suite"] for row in iter_jsonl(out)} == public
    assert manifest["skipped_gated_suites"] == ["gpqa_diamond", "hle_diamond_text"]
    assert manifest["rows"] == 20 and manifest["sha256"] == digest(out)
    assert set(manifest["sources"]) == set(loaded) == set(sources) - set(fetcher.GATED_SUITES)
    assert manifest["suites"]["livebench"]["strata"] == dict.fromkeys(livebench_fixtures()[0], 1)
    assert json.loads(out.with_suffix(".jsonl.manifest.json").read_bytes()) == manifest

    default = tmp_path / "default.jsonl"
    with pytest.raises(SystemExit) as exc:
        fetcher.main(["--out", str(default), *args])
    assert exc.value.code == 2 and loaded[-1] == "gpqa_diamond"
    assert "gated dataset requires authentication" in capsys.readouterr().err
    assert not default.exists()


def test_exported_ladder_keeps_the_distillation_firewall(tmp_path, capsys):
    pack, source, out = (tmp_path / name for name in ("ladder.jsonl", "training.jsonl", "distill"))
    fetcher.write_export(pack, hub_rows(), per_suite=5, seed=42)
    rows = list(iter_jsonl(pack))
    gsm = next(row for row in rows if row["suite"] == "gsm8k")
    gpqa = next(row for row in rows if row["suite"] == "gpqa_diamond")
    humaneval = next(row for row in rows if row["suite"] == "humaneval")
    hle = next(row for row in rows if row["suite"] == "hle_diamond_text")
    references = [gsm["prompt"], gsm["solution"].splitlines()[0], gpqa["choices"][0],
                  humaneval["test_source"], hle["reasoning"]]
    rng = random.Random(3001)
    train = [dict(prompt=rng.randbytes(30).hex(), answer=rng.randbytes(30).hex()) for _ in range(20)]
    train += [dict(prompt=rng.randbytes(30).hex(), answer=value) for value in references]
    source.write_text("".join(json.dumps(row) + "\n" for row in train), encoding="utf-8")
    packer.main(["--out-dir", str(out), "--input-jsonl", str(source), "--exclude-jsonl", str(pack)])
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["rejected"]["contaminated"] == len(references)
    assert manifest["exclusion"] == dict(sha256=digest(pack), rows=30)
    assert manifest["shared_32_byte_windows"] == dict(train_excluded=0, eval_excluded=0, train_eval=0)
    blocked, _ = packer.exclusion_windows(pack)
    assert all(not blocked.intersection(grams((out / name).read_bytes())) for name in manifest["files"])


def test_cli_uses_batched_decode_appends_pinned_ledger_and_preserves_inputs(tmp_path, monkeypatch, capsys):
    snapshot, ledger = tmp_path / "model.pt", tmp_path / "ledger.jsonl"
    snapshot.write_bytes(cli.default_model().snapshot(snapshot_quant="int8"))
    calls = []
    original = CandidateKVCache.append

    def append(cache, observed):
        calls.append(len(observed))
        return original(cache, observed)

    monkeypatch.setattr(CandidateKVCache, "append", append)
    cmd = ["eval-ladder", "--snapshot", str(snapshot), "--tasks-jsonl", str(gate.FIXTURE),
           "--always-wake", "--no-episodic", "--allow-think", "--candidates", "8"]
    for _ in range(2):
        cli.main([*cmd, "--ledger-jsonl", str(ledger)])
    a, b = map(json.loads, capsys.readouterr().out.splitlines())
    assert {k: v for k, v in a.items() if k not in gate.TIMING} == {
        k: v for k, v in b.items() if k not in gate.TIMING}
    assert set(calls) == {7} and b["donor_forward_calls"] == 0
    assert b["overall"]["total"] == 12 and b["bytes_per_second"] > 0 and b["allow_think"]
    assert b["snapshot_sha256"] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert b["tasks_sha256"] == digest(gate.FIXTURE)
    assert re.fullmatch("[0-9a-f]{40}", b["git_commit_sha"])
    assert list(iter_jsonl(ledger)) == [{k: v for k, v in r.items() if k not in ("tasks", "unsupported")}
                                       for r in (a, b)]
    with pytest.raises(SystemExit) as exc:
        cli.main([*cmd, "--ledger-jsonl", str(snapshot)])
    assert exc.value.code == 2 and digest(snapshot) == b["snapshot_sha256"]
