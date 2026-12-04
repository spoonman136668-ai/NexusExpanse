"""Offline entropy branching, cursor isolation, and CLI regression checks."""

import json

import pytest
import torch

from benchmarks.phase69_entropy_boundary_branch_gate import LABELS, LENGTH, PREFIX, engine, tasks, tiny_model
from nexus_expanse.cli import main
from nexus_expanse.entropy_branching import fork_runtime
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import ungraded_candidate


@pytest.mark.parametrize("boundary", [False, True])
@pytest.mark.parametrize("fast", [False, True])
def test_fork_shares_prefill_and_keeps_greedy_exact(boundary, fast, monkeypatch):
    raw = tiny_model(boundary, scripted=True).snapshot(snapshot_quant="int8")
    assert NexusExpanseUnified.restore(raw).snapshot(snapshot_quant="int8") == raw
    search = engine(raw, branch=True, fast=fast)
    restore = search._restore
    restores = []

    def counted():
        restores.append(1)
        return restore()

    monkeypatch.setattr(search, "_restore", counted)
    args = (tasks()[0][1], ungraded_candidate)
    off = engine(raw, fast=fast).run(*args, candidates=1, max_bytes=LENGTH)
    result = search.run(*args, candidates=8, max_bytes=LENGTH, seed=12)
    assert restores == [1]
    assert result.branching["fork_position"] == len(PREFIX)
    assert result.branching["prompt_prefills"] == 1 and result.branching["kv_forks"] == 7
    assert result.decoded_byte_count == len(PREFIX) + 8 * 2
    assert result.donor_forward_calls == 0
    assert {row.raw[len(PREFIX)] for row in result.candidates} == set(LABELS)
    assert [(row.raw, row.logprob) for row in result.candidates] == [
        (row.raw, row.logprob) for row in search.run(*args, candidates=8, max_bytes=LENGTH, seed=12).candidates]
    assert (result.candidates[0].raw, result.candidates[0].logprob) == (off.selected.raw, off.selected.logprob)


def test_no_fork_counts_only_one_physical_decode():
    raw = tiny_model(False, scripted=True).snapshot(snapshot_quant="int8")
    search = engine(raw, branch=True)
    search.branch_entropy_threshold = 8.0
    result = search.run(tasks()[0][1], ungraded_candidate, candidates=8, max_bytes=LENGTH)
    assert result.branching["fork_position"] is None
    assert result.decoded_byte_count == LENGTH
    assert len(result.candidates) == 8 and len({candidate.raw for candidate in result.candidates}) == 1
    with pytest.raises(ValueError, match="8"):
        search.run(tasks()[0][1], ungraded_candidate, candidates=9, max_bytes=LENGTH)


@pytest.mark.parametrize("boundary", [False, True])
def test_fork_copies_mutable_cache_at_rollover(boundary):
    model = engine(tiny_model(boundary, scripted=False).snapshot(snapshot_quant="int8"),
                   fast=True)._restore()
    model.prefill(b"one two three " * 5)
    fork = fork_runtime(model, adapt=False)
    assert fork.backbone is model.backbone
    for pair, copied in zip(model.stream.kv, fork.stream.kv, strict=True):
        for left, right in zip(pair, copied, strict=True):
            assert torch.equal(left, right) and left.data_ptr() != right.data_ptr()
    assert torch.equal(model.step(0).mixed, fork.step(0).mixed)
    previous = model.reader.previous
    fork.step(255)
    assert model.reader.previous == previous and fork.reader.previous == 255


def test_process_flags_thread_through_cli(tmp_path, capsys):
    snapshot = tmp_path / "boundary.pt"
    snapshot.write_bytes(tiny_model(True, scripted=False).snapshot(snapshot_quant="int8"))
    main(["search-verified", "--snapshot", str(snapshot), "--prompt-text", "Compute.\n4 + 5 = ",
          "--candidates", "4", "--max-bytes", "12", "--verifier", "arithmetic",
          "--always-wake", "--no-episodic", "--entropy-branching", "--no-branch-boundary-only",
          "--fast-kv-cache", "--process-verify", "--process-repair"])
    report = json.loads(capsys.readouterr().out)
    assert report["donor_forward_calls"] == 0
    assert report["branching"]["fork_position"] == 0 and report["branching"]["prompt_prefills"] >= 1


def test_eval_ladder_reports_physical_work(tmp_path, capsys):
    snapshot = tmp_path / "dense.pt"
    snapshot.write_bytes(tiny_model(False, scripted=True).snapshot(snapshot_quant="int8"))
    pack = tmp_path / "tasks.jsonl"
    pack.write_text(json.dumps(dict(suite="gsm8k", id="band", prompt=tasks()[0][1].decode(),
                                    answer="42", max_bytes=LENGTH)) + "\n")
    main(["eval-ladder", "--snapshot", str(snapshot), "--tasks-jsonl", str(pack), "--candidates", "8",
          "--always-wake", "--no-episodic", "--entropy-branching"])
    report = json.loads(capsys.readouterr().out)
    assert report["donor_forward_calls"] == 0
    assert report["tasks"][0]["branching"]["prompt_prefills"] == 1
