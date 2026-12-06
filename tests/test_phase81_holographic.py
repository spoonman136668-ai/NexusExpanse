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


@pytest.mark.parametrize("width", [64, 768, 1024])
def test_normalized_block_fwht_is_orthogonal(width):
    x = torch.randn((4, width), generator=torch.Generator().manual_seed(81))
    assert (block_fwht(block_fwht(x)) - x).abs().max().item() <= 1e-5
    assert torch.allclose(block_fwht(x).norm(dim=-1), x.norm(dim=-1))
    assert torch.allclose(block_fwht(torch.eye(width)) @ block_fwht(torch.eye(width)).T,
                          torch.eye(width), atol=1e-5)


@pytest.mark.parametrize("k", [1, 2])
def test_exactly_k_shared_ffn_rows_and_unbiased_combination(k):
    model = core(holographic_modes=4, holographic_top_k=k, holographic_seed=81)
    layer = model.layers[-1].ffn
    assert torch.unique(torch.cat((layer.in_key, layer.out_key)), dim=0).shape == (8, 32)
    assert (layer.in_key.abs() == 1).all() and (layer.out_key.abs() == 1).all()
    assert set(name for name, _ in layer.named_parameters()) == {
        "in_key", "out_key", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias",
        "gate_proj.weight", "gate_proj.bias", "router.weight",
    }
    with torch.no_grad():
        layer.router_bias.copy_(torch.tensor([0.1, 1.0, 0.3, -0.2]))
    x = torch.randn(7, 32)
    logits, chosen = layer.route(x)
    unweighted = []
    for row, modes in zip(x, chosen, strict=True):
        unweighted.append(torch.stack([
            block_fwht(layer.fc2(F.silu(layer.fc1(block_fwht(row * layer.in_key[m]))))) * layer.out_key[m]
            for m in modes
        ]))
    expected = (torch.stack(unweighted) * logits.gather(1, chosen).softmax(-1)[..., None]).sum(1)
    projections = []
    with layer.fc1.register_forward_pre_hook(
        lambda _module, args: projections.append(args[0].numel() // 32)
    ), layer.fc2.register_forward_pre_hook(
        lambda _module, args: projections.append(args[0].numel() // layer.fc2.in_features)
    ):
        actual = layer.project(x)
    assert projections == [7 * k, 7 * k]
    assert torch.allclose(actual, expected, atol=1e-6)
    actual.square().mean().backward()
    assert layer.router.weight.grad.abs().sum() > 0
    assert layer._load.sum().item() == 7 * k
    assert "_load" not in layer.state_dict() and not layer.router_bias.requires_grad
    before, counts = layer.router_bias.clone(), layer._load.clone()
    finish_holographic_step(model)
    torch.testing.assert_close(layer.router_bias, before + layer.gamma * (.25 - counts / counts.sum()),
                               rtol=0, atol=torch.finfo(torch.float32).eps)
    assert not layer._load.any()


def test_top_one_gate_is_exact_in_forward_and_trains_every_router_mode():
    model = core(holographic_modes=4, holographic_top_k=1, holographic_seed=81)
    layer = model.layers[-1].ffn
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router_bias[0] = 0.1
    x = torch.rand(7, 32, generator=torch.Generator().manual_seed(9))
    layer.eval()
    expected = layer.project(x)
    layer.train()
    actual = layer.project(x)
    assert torch.equal(actual, expected)
    actual.square().mean().backward()
    assert torch.isfinite(layer.router.weight.grad).all()
    assert (layer.router.weight.grad.abs().sum(dim=-1) > 0).all()
    assert layer.router_bias.grad is None
    assert layer._load.tolist() == [7, 0, 0, 0]


def test_soft_cap_allows_bias_to_override_extreme_logits():
    layer = core(holographic_modes=4).layers[-1].ffn
    with torch.no_grad():
        layer.router_bias.copy_(torch.tensor([-.6, .6, 0, 0]))
    raw = torch.tensor([[100., -100., 0., 0.]])
    bounded, chosen = layer.select_modes(raw)
    assert torch.equal(bounded, torch.tensor([[.5, -.5, 0., 0.]]))
    assert chosen.item() == 1
    before = layer.router_bias.clone()
    layer.finish_step()
    assert torch.equal(layer.router_bias, before)


def test_checkpoint_and_masks_count_each_boundary_once():
    model = core(holographic_modes=4, boundary_upper_start=4, lower_dim=24, lower_heads=4)
    model.grad_checkpoint = True
    x = torch.tensor([[97, 32, 98, 32, 99], [100, 101, 102, 103, 104]])
    keep = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])
    loss = model.forward_neural(x, route_rows=keep)[0].square().mean()
    loss.backward()
    assert model.layers[-1].ffn._load.sum().item() == 3


@pytest.mark.parametrize("shape", [{}, dict(boundary_upper_start=4),
                                   dict(boundary_upper_start=4, lower_dim=24, lower_heads=4)])
def test_exact_native_int8_and_fast_kv_replay(shape):
    model = core(holographic_modes=4, **shape)
    with torch.no_grad():
        model.layers[-1].ffn.router_bias.copy_(torch.tensor([0.1, 0.2, -0.1, -0.2]))
    runtime = NexusExpanseUnified(model, CompactBigram.restore(b"BG01"))
    raw_fp32 = runtime.snapshot()
    for field in ("router_bias", "in_key", "out_key"):
        assert torch.equal(getattr(model.layers[-1].ffn, field),
                           getattr(NexusExpanseUnified.restore(raw_fp32).backbone.layers[-1].ffn, field))
    raw, report = snapshot_checks(runtime, snapshot_quant="int8")
    assert report["exact_state"] and not any(report["parity"].values())
    normal = NexusExpanseUnified.restore(raw)
    fast = NexusExpanseUnified.restore(raw, fast_decode=True, fast_kv_cache=True)
    for byte in bytes(range(22)) + b"\x00\xff":
        assert torch.equal(normal.step(byte, adapt=False).mixed, fast.step(byte, adapt=False).mixed)
    assert normal.stream.tensor_bytes == fast.stream.tensor_bytes
    assert normal.snapshot(snapshot_quant="int8") == fast.snapshot(snapshot_quant="int8")
