import json
import subprocess
import sys

import pytest
import torch

from benchmarks.gate17_gpu_scaling_harness import initialize_from_snapshot, loss_for
from benchmarks.prefix_causality_dev import run_boundary
from nexus_expanse.boundary_compute import boundary_mask
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.upper_moe import SparseUpperFFN


def model(experts=8, start=1):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(68)
        return NexusExpanseByteCore(dim=32, ffn_mult=2, n_layers=2, max_seq_len=8, dropout=0.,
                                   ffn_kind="dense", boundary_upper_start=start, boundary_stride_cap=5,
                                   upper_moe_experts=experts)


def test_dense_layers_match_and_only_top_k_experts_run():
    candidate, control = model(), model(0)
    assert type(candidate.layers[0].ffn) is type(control.layers[0].ffn)
    for name, param in control.layers[0].named_parameters():
        assert torch.equal(param, dict(candidate.layers[0].named_parameters())[name])
    moe = candidate.layers[1].ffn
    assert isinstance(moe, SparseUpperFFN)
    assert len(moe.experts) == 8 and moe.expert_hidden * moe.top_k == control.layers[1].ffn.fc1.out_features
    calls = []
    handles = [expert.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
               for expert in moe.experts]
    try:
        x = torch.tensor([list(b"abcdefgh"), list(b"a.b:c;de")])
        out, _, auxiliary, _ = candidate.forward_neural(x)
    finally:
        for handle in handles:
            handle.remove()
    assert sum(calls) == int(boundary_mask(x, 5).sum()) * moe.top_k
    assert auxiliary > 0
    (out.square().mean() + auxiliary).backward()
    assert moe.router.weight.grad.abs().max() > 0


def test_switch_balance_is_added_to_training_loss_and_dense_warm_start_preserves_stem():
    candidate, control = model(), model(0)
    source = NexusExpanseUnified(control, default_model().reader.counts)
    initialize_from_snapshot(candidate, source)
    assert torch.equal(candidate.layers[1].ffn.output_bias, control.layers[1].ffn.fc2.bias)
    x = torch.tensor([list(b"a.b,c>d\n")])
    keep = torch.ones_like(x[:, :-1], dtype=torch.bool)
    device = torch.device("cpu")
    value = loss_for(candidate, x, keep, "fp32", device)
    weight = candidate.upper_moe_aux_weight
    candidate.upper_moe_aux_weight = 0
    raw = loss_for(candidate, x, keep, "fp32", device)
    assert (value - raw).item() >= weight / len(candidate.layers[1].ffn.experts)


@torch.inference_mode()
@pytest.mark.parametrize("start", [0, 1])
def test_int8_replay_cache_uses_same_bytes_and_slots(start):
    with forbid_donor_forward() as guard:
        candidate, control = model(start=start), model(0, start)
        counts = default_model().reader.counts
        raw, checks = snapshot_checks(NexusExpanseUnified(candidate, counts), snapshot_quant="int8")
        assert checks["exact_state"] and checks["round_trip_probabilities"] == 0.0
        plain, fast = [NexusExpanseUnified.restore(raw, fast_kv_cache=flag) for flag in (False, True)]
        baseline = NexusExpanseUnified(control, counts)
        sequence = bytes(range(32)) + b"some code: w;"
        full = plain.forward_neural(torch.tensor([list(sequence)]))[0][0]
        for index, byte in enumerate(sequence):
            baseline.step(byte, adapt=False)
            actual = full[index].double().softmax(0)
            for runtime in (plain, fast):
                assert torch.equal(runtime.step(byte, adapt=False).patch, actual)
                assert runtime.stream.tensor_bytes == baseline.stream.tensor_bytes
                assert runtime.stream.upper_slots == baseline.stream.upper_slots
        archived = plain.snapshot(snapshot_quant="int8")
        restored = NexusExpanseUnified.restore(archived, fast_kv_cache=True)
        assert restored.snapshot(snapshot_quant="int8") == archived
        assert torch.equal(plain.step(255, adapt=False).mixed, restored.step(255, adapt=False).mixed)
        assert guard.donor_forward_calls == 0


def test_one_hundred_enabled_prefix_probes():
    report = run_boundary(moe=True)
    assert report["seeds"] == 100 and report["max_diff"] == 0.0 and not report["fails"]


def test_cli_trains_and_verifies_upper_moe_snapshot(tmp_path):
    fit, held, archive = (tmp_path / name for name in ("fit", "held", "model.pt"))
    fit.write_bytes(b"clear note: warm wind\n" * 12)
    held.write_bytes(b"dry field: high cirrus\n" * 8)
    base = [sys.executable, "-m", "nexus_expanse.cli"]
    subprocess.run([*base, "train", "--device", "cpu", "--train-file", str(fit), "--eval-file", str(held),
                    "--directory", str(tmp_path / "run"), "--dim", "32", "--context", "8", "--layers", "2",
                    "--epochs", "1", "--steps-per-epoch", "2", "--batch-per-domain", "2", "--eval-blocks", "2",
                    "--boundary-upper-start", "1", "--upper-moe-experts", "8",
                    "--save-snapshot", str(archive), "--snapshot-quant", "int8"], check=True,
                   stdout=subprocess.DEVNULL)
    report = json.loads(subprocess.check_output([*base, "verify", "--snapshot", str(archive)]))
    assert report["status"] == "PASS" and report["donor_forward_calls"] == 0
    restored = NexusExpanseUnified.restore(archive.read_bytes(), fast_kv_cache=True)
    assert restored.backbone.upper_moe_experts == 8 and restored.backbone.upper_moe_top_k == 2
