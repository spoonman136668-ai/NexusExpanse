"""Offline qualification for Phase 26 graders and verified checkpoint retention."""

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from benchmarks import gate_custody
from benchmarks.dev_artifacts import digest
from nexus_expanse import cli
from nexus_expanse.jepa import state_hash
from nexus_expanse.livebench_eval import evaluate_budgets, suite_from_rows
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import MAX_PROMPT, VerifiedByteSearch

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "2025-04-25"


@pytest.fixture(autouse=True)
def cpu_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("instruction,args,correct,wrong", [
    ("startend:quotation", None, b'"quoted answer"', b'"quoted answer" then more'),
    ("startend:end_checker", {"end_phrase": "End here."}, b"Please. End here.\n", b"Please. end here."),
    ("detectable_format:title", {}, b"<<A Title>>\nA line.", b"<<   >>"),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, b"Main text.\nP.S. Follow up.", b"Main text.\nPS Follow up."),
    ("detectable_content:postscript", {"postscript_marker": "P.P.S"}, b"Main text.\nP.P.S. Follow up.", b"Main text.\nP.S. Follow up."),
    ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"},
     b"Only 2.5 units? Yes!", b"Only 2.5 units."),
    ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "less than"},
     b"One sentence.", b"One sentence. Another one."),
    ("detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2},
     b"SECTION 1\nIntro\n## SECTION 2\nSummary", b"SECTION 1\nIntro with SECTION 2 mentioned"),
    ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "cedar"},
     b'First paragraph.\n\n"Cedar" begins the second.', b"First paragraph.\n\nCedars are trees."),
    ("detectable_format:json_format", {}, b'```JSON\n{"rows":[1,2]}\n```', b'Preface\n{"rows":[1,2]}'),
    ("detectable_format:json_format", {}, b'{"rows":[1,2]}', b'```json\n{"rows":NaN}'),
    ("punctuation:no_comma", {}, b"An answer with no comma.", b"An answer, with a comma."),
    ("change_case:english_capital", {}, b"EVERY WORD IS UPPERCASE.", b"EVERY WORD BUT THIS one."),
    ("change_case:english_lowercase", {}, b"every word is lowercase.", b"one word is Uppercase."),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2},
     b"*One* and **Two**", b"*One* and *  *"),
    ("detectable_content:number_placeholders", {"num_placeholders": 2},
     b"Dear [name], see [date].", b"Dear [name], see []."),
    ("combination:repeat_prompt", {"prompt_to_repeat": "Write a sentence."},
     b"Write a sentence. The end.", b"The end. Write a sentence."),
])
def test_official_ifeval_rules_pass_and_fail(instruction, args, correct, wrong):
    row = dict(question_id="if", category="instruction_following", task="paraphrase",
               turns=["Follow the constraints."], livebench_release_date=RELEASE,
               instruction_id_list=[instruction], kwargs=[args])
    task, = suite_from_rows([row], allow_think=True).tasks
    assert task.verify(correct).passed
    assert task.verify(b"<think>work</think>\n" + correct).passed
    assert not task.verify(wrong).passed
    assert not task.verify(b"<think>" + correct).passed


@pytest.mark.parametrize("task,subtask,truth,correct,wrong", [
    ("math_comp", "amc_12a_2023", "C", rb"Final answer: $\boxed{(c)}$", rb"\boxed{D}"),
    ("amc_12b_2023", None, "C", b"C.", b"AC"),
    ("math_comp", "aime_2025", "048", rb"\boxed{48}", b"4 8"),
    ("math_comp", None, "6/8", rb"\boxed{\frac{3}{4}}", rb"\boxed{\frac{3}{5}}"),
    ("olympiad", "imo", "1, 3, 2", rb"\boxed{1,3,2}", b"1,2,3"),
    ("AMPS_Hard", None, "A   Reduced Form", b"Answer: a reduced form", b"Answer: a different form"),
])
def test_competition_math_uses_exact_normalized_final_answer(task, subtask, truth, correct, wrong):
    row = dict(question_id="math", category="math", task=task, subtask=subtask, ground_truth=truth,
               turns=["Give the final answer."], livebench_release_date=RELEASE)
    item, = suite_from_rows([row], allow_think=True).tasks
    assert item.verify(b"<think>Work\n\nmore work</think>\n" + correct).passed
    assert not item.verify(correct + b"\n" + wrong).passed
    failure = item.verify(b"<think>Unclosed\n" + correct)
    assert not failure.passed and failure.error == "unterminated think block"


def test_zebra_checks_exact_order_and_keeps_unsupported_rows_visible():
    row = dict(question_id="zebra", category="reasoning", task="zebra_puzzle", turns=["Resolve the places."],
               ground_truth="1, police-officer, journalist", livebench_release_date=RELEASE)
    code = dict(question_id="lcb", category="coding", task="LCB_generation", turns=["Use the external runner."],
                livebench_release_date=RELEASE)
    suite = suite_from_rows([row, code], allow_think=True)
    task, = suite.tasks
    assert task.verify(b"<think>steps</think>\nThe answer is **1, Police Officer, Journalist**.").passed
    assert task.verify(b"<solution>1, police officer, journalist</solution>").passed
    assert not task.verify(b"1, journalist, police-officer").passed
    assert not task.verify(b"1, police-officer, journalist, cook").passed
    assert not task.verify(b"<think>1, police-officer, journalist").passed
    assert suite.unsupported[0]["question_id"] == "lcb" and "bounded JSON" in suite.unsupported[0]["reason"]


def test_long_prompt_keeps_full_bytes_and_streams_causally(tmp_path):
    prompt = "Use all the information.\n" * 180 + "Choose the best option."
    row = dict(question_id="long", category="math", task="amc_12a_2023", turns=[prompt],
               ground_truth="C", livebench_release_date=RELEASE)
    suite = suite_from_rows([row], allow_think=True)
    task, = suite.tasks
    assert task.prompt == prompt.encode() and 4096 < len(task.prompt) <= MAX_PROMPT
    too_long = suite_from_rows([{**row, "turns": ["x" * (MAX_PROMPT + 1)]}])
    assert not too_long.tasks and "byte limit" in too_long.unsupported[0]["reason"]

    raw = cli.default_model().snapshot(snapshot_quant="int8")
    engine = VerifiedByteSearch(raw, always_wake=True, no_episodic=True)
    observed = b"C\n"
    prefix = engine.forecast_trace(task.prompt, observed)
    a = engine.forecast_trace(task.prompt, observed + b"last one")
    b = engine.forecast_trace(task.prompt, observed + b"last two")
    assert (a[:len(prefix)] - b[:len(prefix)]).abs().max().item() == 0.0
    assert (a[:len(prefix)] - prefix).abs().max().item() == 0.0
    reference = NexusExpanseUnified.restore(raw, fast_decode=True)
    reference.reader.minimum_probability = 2.0
    reference.no_episodic = True
    assert torch.equal(reference.prefill(task.prompt, adapt=False).mixed, prefix[0])
    assert reference.reader.deep_calls == len(task.prompt)
    reports, _ = evaluate_budgets(engine, suite, (1,), max_bytes=1, allow_think=True)
    assert reports[1]["counts"]["math"]["total"] == 1 and reports[1]["donor_forward_calls"] == 0


def _train_worker(*argv):
    # Allow this fixture to run in a working tree while preserving real subprocess resume.
    worker = """
import sys
from nexus_expanse import cli
from benchmarks import gate17_gpu_scaling_harness
original = gate17_gpu_scaling_harness.git
gate17_gpu_scaling_harness.git = lambda *args: b'' if args[0] == 'status' else original(*args)
sys.exit(cli.main(sys.argv[1:]))
"""
    result = subprocess.run([sys.executable, "-c", worker, *map(str, argv)], cwd=ROOT,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]


def test_pruned_cli_cold_resume_preserves_optimizer_and_export_bytes(tmp_path):
    fit, held = tmp_path / "fit.bin", tmp_path / "held.bin"
    fit.write_bytes(b"Local train bytes and reversible transformations.\n" * 12)
    held.write_bytes(b"Distinct evaluation narrative with different wording.\n" * 8)
    common = ("train", "--train-file", fit, "--eval-file", held, "--device", "cpu",
              "--dim", 32, "--context", 16, "--use-sdpa", "--seed", 2601, "--epochs", 3,
              "--steps-per-epoch", 2, "--eval-blocks", 1, "--batch-per-domain", 1)
    pruned, retained = tmp_path / "pruned", tmp_path / "retained"
    pruned_snapshot, retained_snapshot = tmp_path / "pruned.pt", tmp_path / "retained.pt"
    results = []
    for epoch in range(1, 4):
        run = (*common, "--keep-last-checkpoint", "--epoch-limit", 1, "--directory", pruned)
        if epoch == 3:
            run += ("--save-snapshot", pruned_snapshot, "--snapshot-quant", "int8")
        results = _train_worker(*run)
        assert sorted(p.name for p in pruned.glob("gate17-epoch-*.pt")) == [f"gate17-epoch-{epoch:02}.pt"]
        assert len(list(pruned.glob("gate17-epoch-*.intent.json"))) == epoch
        assert len(list(pruned.glob("gate17-epoch-*.pruned.json"))) == epoch - 1
        for previous in range(1, epoch + 1):
            assert (pruned / f"gate17-epoch-{previous:02}.json").is_file()

    baseline = _train_worker(*common, "--epoch-limit", 3, "--directory", retained, "--save-snapshot",
                             retained_snapshot, "--snapshot-quant", "int8")[-1]
    a, b = [json.loads((directory / "gate17.json").read_bytes()) for directory in (pruned, retained)]
    assert a["identity"]["keep_last_checkpoint"] is True and "keep_last_checkpoint" not in b["identity"]
    assert a["cold_equal"] is b["cold_equal"] is True and a["final_hash"] == b["final_hash"]
    assert a["checkpoint_sha256"] == b["checkpoint_sha256"]
    assert [epoch["sha256"] for epoch in a["epochs"]] == [epoch["sha256"] for epoch in b["epochs"]]
    assert [epoch["losses"] for epoch in a["epochs"]] == [epoch["losses"] for epoch in b["epochs"]]
    assert [epoch["telemetry"]["optimizer_steps_at_start"] for epoch in a["epochs"]] == [0, 2, 4]
    assert len({epoch["telemetry"]["worker_pid"] for epoch in a["epochs"]}) == 3
    assert len(list(retained.glob("gate17-epoch-*.pt"))) == 3
    assert not list(retained.glob("*.pruned.json"))
    assert len(a["fresh_evaluation"]["parity"]) == 4 and set(a["fresh_evaluation"]["parity"].values()) == {0.0}
    assert results[-1]["snapshot_sha256"] == baseline["snapshot_sha256"] == digest(pruned_snapshot)
    assert pruned_snapshot.read_bytes() == retained_snapshot.read_bytes()
    assert results[-1]["donor_forward_calls"] == baseline["donor_forward_calls"] == 0


def _epoch_run(tmp_path):
    identity = {"keep_last_checkpoint": True}
    run = gate_custody.EpochRun(tmp_path, "trial", identity, 3, 1)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters())

    def epoch(_number):
        opt.zero_grad()
        return [gate_custody.update(model, opt, model(torch.ones(1, 2)).square().sum())]

    def advance():
        return run.advance(model, opt, 1, epoch, lambda path: (state_hash(model), 0.0, 0),
                           dict, state_hash(model))

    return run, advance


def test_corrupt_successor_never_deletes_old_checkpoint(tmp_path, monkeypatch):
    run, advance = _epoch_run(tmp_path)
    advance()
    commit = gate_custody.atomic

    def corrupt(path, value):
        commit(path, value)
        if path == run.paths(2)[2]:
            with run.paths(2)[1].open("ab") as stream:
                stream.write(b"bad")

    monkeypatch.setattr(gate_custody, "atomic", corrupt)
    with pytest.raises(ValueError, match="epoch identity or hash mismatch"):
        advance()
    assert run.paths(1)[1].is_file() and not run.prune_path(1).exists()


def test_pruning_retries_interrupted_unlink_and_rejects_unreceipted_loss(tmp_path, monkeypatch):
    run, advance = _epoch_run(tmp_path)
    advance()
    first = run.paths(1)[1]
    unlink = Path.unlink

    def interrupted(path, *args, **kwargs):
        if path == first:
            raise PermissionError("simulated open checkpoint")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupted)
        with pytest.raises(PermissionError, match="simulated open checkpoint"):
            advance()
    assert first.is_file() and run.prune_path(1).is_file()
    assert len(run.history()) == 2
    result = advance()
    assert result["cold_equal"] and not first.exists() and not run.paths(2)[1].exists()
    run.prune_path(1).unlink()
    with pytest.raises(RuntimeError, match="without a pruning receipt"):
        run.history()
