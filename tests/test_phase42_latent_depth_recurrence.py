"""Regression checks for tied recurrent depth and distinct causal KV cursors."""

import io

import pytest
import torch

from nexus_expanse.cli import default_model
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.unified import NexusExpanseUnified


@pytest.mark.parametrize(("layers", "steps"), [(0, 3), (2, 1), (0, 1)])
def test_disabled_is_byte_identical(layers, steps):
    baseline = default_model()
    model = default_model(recur_layers=layers, recur_steps=steps)
    x = torch.tensor([[0, 255, 41, 19]])
    assert torch.equal(baseline.forward_neural(x)[0], model.forward_neural(x)[0])
    assert baseline.snapshot(snapshot_quant="int8") == model.snapshot(snapshot_quant="int8")


@pytest.mark.parametrize("steps", [2, 3, 4])
def test_tied_weights_independent_cache_and_rollover(steps):
    model = default_model(recur_layers=1, recur_steps=steps)
    core = model.backbone
    layers = core.execution_layers()
    assert len(layers) == 1 + steps
    assert all(layer is core.layers[-1] for layer in layers[1:])
    assert sum(p.numel() for p in core.parameters()) == sum(p.numel() for p in default_model().backbone.parameters())
    cache = core.new_kv_cache()
    assert len(cache.kv) == len(layers)
    assert len({keys.data_ptr() for keys, _ in cache.kv}) == len(layers)
    raw = bytes(range(36))
    logits = core.forward_neural(torch.tensor([list(raw[:32])]))[0][0]
    for index, byte in enumerate(raw):
        actual = cache.append(byte)
        expected = logits[index] if index < 32 else core.forward_neural(
            torch.tensor([list(raw[index-31:index+1])]))[0][0, -1]
        assert torch.equal(actual, expected)


def test_int8_rebuild_and_candidate_lanes():
    model = default_model(recur_layers=2, recur_steps=3)
    raw = model.snapshot(snapshot_quant="int8")
    assert torch.load(io.BytesIO(raw), weights_only=True)["config"]["recur_steps"] == 3
    assert torch.load(io.BytesIO(raw), weights_only=True)["config"]["recur_layers"] == 2
    with forbid_donor_forward() as guard:
        a, b = (NexusExpanseUnified.restore(raw, fast_decode=True) for _ in range(2))
        assert len(a.stream.kv) == 6
        prefix = bytes(range(28))
        assert torch.equal(a.prefill(prefix).mixed, b.prefill(prefix).mixed)
        c = NexusExpanseUnified.restore(a.snapshot(snapshot_quant="int8"), fast_decode=True)
        lane = a.stream.fork_candidates(2)
        for byte in range(8):
            expected = b.stream.append(byte)
            decoded = lane.append([byte, byte])
            assert torch.equal(decoded, expected.expand_as(decoded))
            assert torch.equal(c.stream.append(byte), expected)
    assert guard.donor_forward_calls == 0
