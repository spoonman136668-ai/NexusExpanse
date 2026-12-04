"""FP8 training and completion-local repetition regressions."""

import itertools
import json

import pytest
import torch

from benchmarks.phase13_warmstart_train import cli
from benchmarks.phase70_fp8_and_rep_guard_gate import CLEAN, GUARD, LOOPING, fixture, loop_count, proposals
from nexus_expanse.fp8 import FP8Linear, enable_fp8_training
from nexus_expanse.repetition_guard import RepetitionGuard
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.cli import default_model


def test_cpu_fp8_linear_has_finite_deterministic_gradients_and_master_weights():
    generator = torch.Generator().manual_seed(23)
    x = torch.randn(17, 32, generator=generator, requires_grad=True)
    weight = torch.randn(48, 32, generator=generator, requires_grad=True)
    bias = torch.zeros(48, requires_grad=True)
    original = weight.detach().clone()
    output = FP8Linear.apply(x, weight, bias)
    assert torch.equal(output, FP8Linear.apply(x, weight, bias))
    baseline = torch.nn.functional.linear(x, weight, bias)
    assert (output - baseline).norm() / baseline.norm() < 0.08
    output.square().mean().backward()
    assert torch.equal(original, weight)
    assert all(p.dtype == torch.float32 and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in (x, weight, bias))


def test_guard_penalizes_signs_and_masks_only_generated_matches():
    logits = torch.linspace(-4, 4, 256)
    guard = RepetitionGuard(2, 2, 3)
    output = b"\x03\x04\x05\x03\x04"
    adjusted = guard.logits(logits, output)
    assert adjusted[3] == logits[3] * 2 and adjusted[4] == logits[4] * 2
    assert torch.isneginf(adjusted[5])
    assert torch.equal(guard.logits(logits, b""), logits)
    assert RepetitionGuard(2, 1).logits(logits, b"\xff")[255] == logits[255] / 2
    assert torch.equal(RepetitionGuard(ngram=1).logits(logits, bytes(range(256))), logits)
    sparse = torch.zeros(256)
    sparse[5] = 1
    adjusted = guard.probabilities(sparse, output)
    assert adjusted[5] == 0 and torch.isclose(adjusted.sum(), torch.tensor(1.0))


@pytest.mark.parametrize("boundary,branch", tuple(itertools.product((False, True), repeat=2)))
def test_guard_preserves_clean_answers_and_breaks_native_cache_loops(boundary, branch):
    payload = fixture(boundary, LOOPING, 900)
    old = proposals(payload, 900, branch, True)
    new = proposals(payload, 900, branch, True, **GUARD)
    clean = proposals(fixture(boundary, CLEAN, 900), 900, branch, True, **GUARD)
    assert all(loop_count(c.raw) for c in old.candidates)
    assert all(not loop_count(c.raw) for c in new.candidates)
    assert all(c.raw == CLEAN for c in clean.candidates)
    assert old.donor_forward_calls == new.donor_forward_calls == clean.donor_forward_calls == 0
    if branch:
        assert new.branching["kv_forks"] == 7


def test_decode_uses_only_completion_bytes(tmp_path):
    snapshot = tmp_path / "scripted.pt"
    snapshot.write_bytes(fixture(False, CLEAN, 900))
    decoded = cli("decode", "--snapshot", snapshot, "--prompt-text", "x:", "--always-wake", "--no-episodic",
                  "--max-bytes", 48, "--fast-kv-cache", "--repetition-penalty", 2, "--rep-window", 64,
                  "--no-repeat-ngram", 1)
    assert bytes.fromhex(decoded["generated_hex"]) == CLEAN


def test_fp8_configuration_does_not_change_inference_or_snapshot():
    runtime = default_model()
    before = runtime.snapshot(snapshot_quant="int8")
    enable_fp8_training(runtime.backbone)
    assert runtime.snapshot(snapshot_quant="int8") == before
    assert NexusExpanseUnified.restore(before).snapshot(snapshot_quant="int8") == before


@pytest.mark.parametrize("boundary", [False, True])
def test_train_cli_writes_standard_int8_snapshot(tmp_path, boundary):
    train, evaluation = tmp_path / "train.bin", tmp_path / "eval.bin"
    train.write_bytes(b"raw byte training projects a causal sequence\n" * 5)
    evaluation.write_bytes(b"held data contains a distinct text sequence\n" * 5)
    snap = tmp_path / "model.pt"
    run = tmp_path / "run"
    flags = ["--boundary-upper-start", "1"] if boundary else []
    report = cli("train", "--train-file", train, "--eval-file", evaluation, "--directory", run,
                 "--device", "cpu", "--dim", 32, "--context", 16, "--layers", 2, "--skill-backbone",
                 "--epochs", 1, "--steps-per-epoch", 2, "--batch-per-domain", 1, "--eval-blocks", 1,
                 "--snapshot-quant", "int8", "--save-snapshot", snap, "--fp8-train", *flags)
    assert json.loads((run / "gate17.json").read_bytes())["identity"]["fp8_train"]
    verified = cli("verify", "--snapshot", snap)
    assert report["exact_state"] and verified["exact_state"]
    assert not any(verified["parity"].values()) and verified["donor_forward_calls"] == 0
