"""Offline layer growth checks against native training and snapshot paths."""

from io import BytesIO
import hashlib
import json
import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from nexus_expanse import cli
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.depth_growth import grow_snapshot
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified
from test_phase48_muon_optimizer import train_cli


def snapshot(depth=4, kind="dense", quant="fp32", *, cursor=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(81)
        model = NexusExpanseByteCore(n_layers=depth, dim=32, n_heads=4, ffn_mult=2,
                                     max_seq_len=16, dropout=0, ffn_kind=kind, untied_readout=True)
    table = np.zeros((256, 256), dtype="<u4")
    observed = np.frombuffer(b"sample raw bytes " * 4, dtype=np.uint8)
    np.add.at(table, (observed[:-1], observed[1:]), 1)
    counts = CompactBigram.from_dense(table)
    runtime = NexusExpanseUnified(model, counts)
    if cursor:
        for byte in b"nexus state":
            runtime.step(byte)
    return runtime.snapshot(snapshot_quant=quant)


@pytest.mark.parametrize("depth", [6, 8])
@pytest.mark.parametrize("strategy", ["interleave", "top"])
def test_step_zero_logits_bpb_original_weights_and_cursor(depth, strategy):
    raw = snapshot(cursor=True)
    archive, receipt = grow_snapshot(raw, depth, strategy=strategy)
    source = NexusExpanseUnified.restore(raw)
    grown = NexusExpanseUnified.restore(archive)
    assert receipt["max_logit_diff"] == receipt["source_logit_diff"] == 0
    assert receipt["grown_bpb"] == receipt["source_bpb"]
    assert receipt["donor_forward_calls"] == 0
    x = torch.tensor([[0, 255, 128, 2, 7, 32, 10]])
    y = x.roll(shifts=-1, dims=1)
    with torch.inference_mode():
        a = source.forward_neural(x)[0]
        b = grown.forward_neural(x)[0]
        assert torch.equal(a, b)
        assert torch.equal(F.cross_entropy(a[0], y[0]), F.cross_entropy(b[0], y[0]))
        for byte in b"next":
            assert torch.equal(source.step(byte, adapt=False).mixed, grown.step(byte, adapt=False).mixed)
    kept = [p for i, p in enumerate(receipt["layer_parents"]) if i not in receipt["inserted_layers"]]
    assert kept == list(range(4))
    for i, parent in enumerate(receipt["layer_parents"]):
        original = source.backbone.layers[parent].state_dict()
        candidate = grown.backbone.layers[i].state_dict()
        for name, value in original.items():
            is_output = name.startswith(("attn.out_proj.", "ffn.fc2."))
            if i in receipt["inserted_layers"] and is_output:
                assert torch.count_nonzero(candidate[name]) == 0
            else:
                assert torch.equal(value, candidate[name])


@pytest.mark.parametrize("kind", ["dense", "monarch"])
def test_new_projections_receive_gradient_and_blocks_diverge(kind):
    archive, receipt = grow_snapshot(snapshot(kind=kind), 8)
    model = NexusExpanseUnified.restore(archive).backbone.train().requires_grad_(True)
    for layer in model.layers:
        layer.ffn.enable_skip = False
    x = torch.tensor([[5, 1, 0, 233, 128, 2, 255, 7, 10]])
    y = x.roll(shifts=-1, dims=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    gates = []
    for index in receipt["inserted_layers"]:
        layer = model.layers[index]
        projection = layer.ffn.fc2
        gates.append((layer.attn.out_proj.weight, projection.weight if kind == "dense" else projection.b2))
    for _ in range(2):
        optimizer.zero_grad()
        loss = F.cross_entropy(model.forward_neural(x)[0][0], y[0])
        loss.backward()
        assert all(torch.count_nonzero(weight.grad) for pair in gates for weight in pair)
        optimizer.step()
    assert all(torch.count_nonzero(weight) for pair in gates for weight in pair)
    assert any(not torch.equal(first[0], gates[0][0]) for first in gates[1:])


@pytest.mark.parametrize("quant", ["fp16", "bf16", "int8"])
def test_quantized_defaults_and_precision_conversion(quant):
    archive, report = grow_snapshot(snapshot(quant=quant), 6)
    model = NexusExpanseUnified.restore(archive)
    assert report["snapshot_quant"] == model.snapshot_quant == quant
    assert report["max_logit_diff"] == report["source_logit_diff"] == 0
    assert model.snapshot(snapshot_quant=quant) == archive
    packed, converted = grow_snapshot(snapshot(), 6, snapshot_quant=quant)
    assert converted["max_logit_diff"] == 0
    assert converted["reference_bpb"] == converted["grown_bpb"]
    if quant == "bf16":
        state = torch.load(BytesIO(packed), weights_only=True)
        assert state["backbone"]["emb.weight"].dtype == torch.bfloat16


def test_cli_grows_large_integer_depth_and_retains_immutable_source(tmp_path, capsys):
    base, output = tmp_path / "base.pt", tmp_path / "grown.pt"
    base.write_bytes(snapshot(depth=16))
    initial = base.read_bytes()
    cli.main(["grow-snapshot", "--init-snapshot", str(base), "--target-layers", "24",
              "--out", str(output), "--snapshot-quant", "int8"])
    result = json.loads(capsys.readouterr().out)
    assert result["target_layers"] == 24 and result["snapshot_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert base.read_bytes() == initial
    assert len(NexusExpanseUnified.restore(output.read_bytes()).backbone.layers) == 24
    with pytest.raises(ValueError, match="strictly exceed"):
        grow_snapshot(initial, 16)
    with pytest.raises(ValueError, match="size limit"):
        grow_snapshot(initial, 10**9)


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_cli_finetunes_arbitrary_grown_depth_with_wsd_ema_vicreg(tmp_path, optimizer):
    fit, held = tmp_path / "fit", tmp_path / "held"
    fit.write_bytes(b"focused fit data for growth\n" * 12)
    held.write_bytes(b"independent held continuation\n" * 10)
    start, output, run = tmp_path / "grown.pt", tmp_path / "trained.pt", tmp_path / "run"
    archive, before = grow_snapshot(snapshot(), 5)
    start.write_bytes(archive)
    train_cli("--device", "cpu", "--train-file", fit, "--eval-file", held, "--directory", run,
              "--init-snapshot", start, "--layers", 5, "--epochs", 1, "--steps-per-epoch", 2,
              "--batch-per-domain", 1, "--eval-blocks", 1, "--optimizer", optimizer, "--lr-schedule", "wsd",
              "--ema-decay", .98, "--vicreg-weight", .01, "--save-snapshot", output, "--snapshot-quant", "int8")
    runtime = NexusExpanseUnified.restore(output.read_bytes())
    assert len(runtime.backbone.layers) == 5
    layer = runtime.backbone.layers[before["inserted_layers"][0]]
    assert torch.count_nonzero(layer.attn.out_proj.weight) and torch.count_nonzero(layer.ffn.fc2.weight)
    expected, checks = snapshot_checks(runtime)
    assert expected == output.read_bytes() and checks["exact_state"]
    assert checks["round_trip_probabilities"] == 0 and not any(checks["parity"].values())
    receipt = json.loads((run / "gate17.json").read_bytes())
    assert receipt["donor_forward_calls"] == 0
    assert math.isfinite(next(iter(receipt["fresh_evaluation"]["validation"].values()))["bpb"])
