import io

import pytest
import torch
from torch.nn import functional as F

from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.holographic import block_fwht, finish_holographic_step
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified


def core(**config):
    return NexusExpanseByteCore(dim=32, n_layers=5, n_heads=4, ffn_mult=2, max_seq_len=16,
                               ffn_kind="dense", dropout=0, enable_skip=False, **config)


def test_single_mode_runs_shared_projections_without_routing():
    model = core(holographic_modes=1, holographic_seed=81)
    layer = model.layers[-1].ffn
    assert layer.in_key.shape == layer.out_key.shape == (32,)
    assert (layer.in_key.abs() == 1).all() and (layer.out_key.abs() == 1).all()
    assert not torch.equal(layer.in_key, layer.out_key)
    assert not hasattr(layer, "router") and not hasattr(layer, "router_bias") and not hasattr(layer, "_load")
    assert set(dict(layer.named_parameters())) == {
        "in_key", "out_key", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias",
        "gate_proj.weight", "gate_proj.bias",
    }
    assert not any("router" in key for key in model.state_dict())

    x = torch.randn(7, 32)
    expected = block_fwht(layer.fc2(F.silu(layer.fc1(block_fwht(x * layer.in_key))))) * layer.out_key
    dimensions = []
    with layer.fc1.register_forward_pre_hook(lambda _module, args: dimensions.append(args[0].shape)), (
        layer.fc2.register_forward_pre_hook(lambda _module, args: dimensions.append(args[0].shape))
    ):
        actual = layer.project(x)
    assert dimensions == [(7, 32), (7, 64)]
    assert torch.equal(actual, expected)
    actual.square().mean().backward()
    assert layer.in_key.grad.abs().sum() > 0
    assert layer.out_key.grad.abs().sum() > 0
    finish_holographic_step(model)


@pytest.mark.parametrize("settings", [{}, dict(boundary_upper_start=4),
                                      dict(boundary_upper_start=4, lower_dim=24, lower_heads=4)])
def test_single_mode_exact_int8_cache_and_rolling_repack(settings):
    model = core(holographic_modes=1, **settings)
    dense = NexusExpanseUnified(core(**settings), CompactBigram.restore(b"BG01"))
    runtime = NexusExpanseUnified(model, CompactBigram.restore(b"BG01"))
    raw, checks = snapshot_checks(runtime, snapshot_quant="int8")
    assert checks["exact_state"] and not any(checks["parity"].values())
    normal = NexusExpanseUnified.restore(raw)
    fast = NexusExpanseUnified.restore(raw, fast_decode=True, fast_kv_cache=True)
    assert torch.equal(model.layers[-1].ffn.in_key, normal.backbone.layers[-1].ffn.in_key)
    for observed in bytes(range(22)) + b"\xff\x00":
        assert torch.equal(normal.step(observed, adapt=False).mixed, fast.step(observed, adapt=False).mixed)
        dense.step(observed, adapt=False)
    assert dense.stream.tensor_bytes == normal.stream.tensor_bytes == fast.stream.tensor_bytes
    assert normal.snapshot(snapshot_quant="int8") == fast.snapshot(snapshot_quant="int8")
    assert NexusExpanseUnified.restore(raw).snapshot(snapshot_quant="int8") == raw


@pytest.mark.parametrize("quant,dtype", [("fp32", torch.float32), ("fp16", torch.float16), ("int8", torch.int8)])
def test_legacy_single_mode_archives_restore_without_router(quant, dtype):
    model = core(holographic_modes=1, boundary_upper_start=4)
    pure = NexusExpanseUnified(model, CompactBigram.restore(b"BG01"))
    original = pure.snapshot(snapshot_quant=quant)
    payload = torch.load(io.BytesIO(original), weights_only=True)
    prefix = "layers.4.ffn."
    state = payload["backbone"]
    state[prefix + "router.weight"] = torch.zeros((1, 32), dtype=dtype)
    state[prefix + "router_bias"] = torch.tensor([.5])
    for field in ("in_key", "out_key"):
        key = prefix + field
        state[key] = (state[key][None] * (127 if quant == "int8" else 1)).to(dtype)
        if quant == "int8":
            payload["int8_scales"][key] = torch.tensor([[1 / 127]])
    if quant == "int8":
        payload["int8_scales"][prefix + "router.weight"] = torch.ones((1, 1))
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    restored = NexusExpanseUnified.restore(buffer.getvalue())
    assert not hasattr(restored.backbone.layers[-1].ffn, "router")
    for key, value in NexusExpanseUnified.restore(original).backbone.state_dict().items():
        assert torch.equal(restored.backbone.state_dict()[key], value)
    assert restored.snapshot(snapshot_quant=quant) == original
