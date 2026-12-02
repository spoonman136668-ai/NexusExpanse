"""Same-prompt pair integrity and resumable raw-byte DPO."""

import json
from pathlib import Path
import subprocess
import sys
import weakref

import pytest
import torch

from nexus_expanse import cli, dpo
from nexus_expanse.livebench_eval import Task
from nexus_expanse.self_distill import preference_pairs
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import ByteCandidate, SearchResult, Verification, VerifiedByteSearch
from scripts.prepare_gpu_corpus import grams

ROOT = Path(__file__).resolve().parents[1]


def candidates(*responses):
    return tuple(ByteCandidate(raw, -1.0, Verification(False, 0, 0, None), 0.0) for raw in responses)


def test_pair_regrades_math_and_excludes_false_equations_and_heldout_sides():
    prompt = b"Calculate these two steps and give the answer.\n2+3="

    def verify(raw):
        passed = raw == b"5"
        return Verification(passed, int(passed), 1, None)

    task = Task("math", "math", prompt, verify, 100, b"\n\n", "arithmetic")
    right = b"<think>2+3=5</think>\n5\n\n"
    wrong_process = b"<think>2+3=4</think>\n5\n\n"
    wrong_answer = b"<think>2+3=5</think>\n4\n\n"
    pool = candidates(right, wrong_process, right, wrong_answer)
    rows = preference_pairs(task, pool, verify, count=2, blocked=(), math_task=True, process=True)
    assert [row["chosen_hex"] for row in rows] == [right.hex(), right.hex()]
    assert [row["rejected_hex"] for row in rows] == [wrong_process.hex(), wrong_answer.hex()]
    blocked = set(grams((prompt + wrong_process)[-32:]))
    rows = preference_pairs(task, pool, verify, count=2, blocked=blocked, math_task=True, process=True)
    assert [row["rejected_hex"] for row in rows] == [wrong_answer.hex()]
    assert not preference_pairs(task, pool, verify, count=2, blocked=(), heldout_prompts={prompt})


def test_harvest_cli_writes_deterministic_code_pairs_and_blocks_short_holdout_prompt(monkeypatch, tmp_path, capsys):
    model, tasks, exclusions = (tmp_path / name for name in ("base.pt", "tasks.jsonl", "held.jsonl"))
    model.write_bytes(cli.default_model().snapshot())
    prompt, blocked_prompt = "# fixture\ndef f(x):\n", "# held\ndef f(x):\n"
    rows = [dict(suite="humaneval", id=key, prompt=text, tests=[dict(args=[2], expected=3)])
            for key, text in (("fit", prompt), ("held", blocked_prompt), ("same-id", "# new\ndef f(x):\n"))]
    tasks.write_text("".join(json.dumps(row) + "\n" for row in rows))
    exclusions.write_text(json.dumps(dict(prompt=blocked_prompt)) + "\n"
                          + json.dumps(dict(suite="humaneval", id="same-id", prompt="# old")) + "\n")
    right, wrong = b"    return x + 1\n", b"    return x + 2\n"

    class Engine:
        snapshot_sha256 = "a" * 64

        def __init__(self, *_args, **_kwargs):
            pass

        def run(self, raw, verify, **options):
            return SearchResult(candidates(right, wrong), 0)

    monkeypatch.setattr(cli, "VerifiedByteSearch", Engine)
    data = []
    for i in range(2):
        path = tmp_path / f"{i}.jsonl"
        cli.main(["harvest-verified", "--snapshot", str(model), "--tasks-jsonl", str(tasks),
                  "--out-bin", str(tmp_path / f"{i}.bin"), "--pairs-out", str(path),
                  "--exclude-jsonl", str(exclusions), "--max-pairs-per-task", "1"])
        assert json.loads(capsys.readouterr().out)["preference_pairs"] == 1
        data.append(path.read_bytes())
    assert data[0] == data[1]
    row = json.loads(data[0])
    assert row == dict(task_id="humaneval/fit", prompt_hex=prompt.encode().hex(),
                       chosen_hex=right.hex(), rejected_hex=wrong.hex())


def test_reference_scores_match_live_response_bytes_and_model_is_released(monkeypatch):
    payload = cli.default_model().snapshot()
    pair = dpo.Pair("task", b"a prompt:", b"yes", b"no")
    saved = NexusExpanseUnified.restore
    weights = []

    def restore(payload):
        unified = saved(payload)
        weights.append(weakref.ref(unified.backbone))
        return unified

    monkeypatch.setattr(dpo.NexusExpanseUnified, "restore", restore)
    reference = dpo.precompute_reference(payload, [pair])[0]
    assert weights[0]() is None
    live = saved(payload).backbone
    with torch.inference_mode():
        expected = []
        for raw in (pair.chosen, pair.rejected):
            data = torch.tensor([list(pair.prompt + raw)])
            logits = live.forward_neural(data[:, :-1])[0].log_softmax(-1)
            gathered = logits.gather(-1, data[:, 1:, None]).squeeze(-1)
            expected.append(float(gathered[:, len(pair.prompt) - 1:].double().sum()))
    assert reference == pytest.approx(expected, abs=1e-5)


def test_response_mask_and_repeat_cap_include_prompt_aliases():
    pairs = (dpo.Pair("a", b"abc", b"XY", b"Q"), dpo.Pair("alias", b"abc", b"Z", b"R"),
             dpo.Pair("b", b"hi", b"X", b"YZ"))
    inputs, targets, keep = dpo.response_batch(pairs[:1], 10, "cpu")
    assert inputs[0, keep[0]].tolist() == list(b"cX")
    assert targets[0, keep[0]].tolist() == list(b"XY")
    assert targets[1, keep[1]].tolist() == list(b"Q")
    plans = dpo.plan_epochs(pairs, 3, 3, 20)
    assert all(len(plan) == 2 for plan in plans)
    assert [next(i for i in plan if i != 2) for plan in plans] == [0, 1, 0]
    with pytest.raises(ValueError, match="max-repeat-per-task"):
        dpo.plan_epochs(pairs, 4, 3, 20)


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_dpo_cli_resume_reuses_reference_and_replays_int8(tmp_path, optimizer):
    model, pair_file = tmp_path / "base.pt", tmp_path / "pairs.jsonl"
    model.write_bytes(cli.default_model().snapshot(snapshot_quant="int8"))
    pair_file.write_text("".join(json.dumps(dict(task_id=str(i), prompt_hex=bytes((i, 255)).hex(),
                                                chosen_hex=b"ok".hex(), rejected_hex=b"no".hex())) + "\n"
                                 for i in (0, 1, 2)))

    def call(*args):
        process = subprocess.run([sys.executable, "-m", "nexus_expanse.cli", "train-dpo",
                                  "--init-snapshot", str(model), "--pairs-jsonl", str(pair_file),
                                  "--optimizer", optimizer, "--vicreg-weight", "0.001",
                                  "--max-repeat-per-task", "2", "--batch-size", "2", *map(str, args)],
                                 cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert process.returncode == 0, process.stdout + process.stderr
        return json.loads(process.stdout.splitlines()[-1])

    direct, restarted = tmp_path / "direct", tmp_path / "restarted"
    snapshot, resumed = tmp_path / "direct.pt", tmp_path / "resumed.pt"
    a = call("--directory", direct, "--save-snapshot", snapshot, "--snapshot-quant", "int8")
    first = call("--directory", restarted, "--epoch-limit", 1)
    assert not first["completed"]
    ref = restarted / "reference.json"
    old_mtime = ref.stat().st_mtime_ns
    b = call("--directory", restarted, "--save-snapshot", resumed, "--snapshot-quant", "int8")
    assert ref.stat().st_mtime_ns == old_mtime
    assert a["reference_sha256"] == b["reference_sha256"] == first["reference_sha256"]
    assert a["steps"] == b["steps"] == 4 and a["tasks_per_epoch"] == 3
    assert a["neural_state_sha256"] == b["neural_state_sha256"]
    assert a["donor_forward_calls"] == b["donor_forward_calls"] == 0
    for i in (1, 2):
        filename = f"dpo-epoch-{i:02}.pt"
        assert (direct / filename).read_bytes() == (restarted / filename).read_bytes()
    assert snapshot.read_bytes() == resumed.read_bytes()
    traces = [VerifiedByteSearch(path.read_bytes()).forecast_trace(b"p", bytes(range(256)))
              for path in (snapshot, resumed)]
    assert torch.equal(traces[0].view(torch.int64), traces[1].view(torch.int64))
