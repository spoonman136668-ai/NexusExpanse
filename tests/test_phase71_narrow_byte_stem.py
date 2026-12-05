import pytest
import torch

from nexus_expanse.boundary_compute import boundary_mask
from nexus_expanse.core import NexusExpanseByteCore


@pytest.mark.parametrize("options", [
    {"lower_dim": 16},
    {"lower_dim": 16, "boundary_upper_start": 0},
    {"lower_dim": 32, "boundary_upper_start": 1},
    {"lower_dim": -8, "boundary_upper_start": 1},
    {"lower_heads": 2, "boundary_upper_start": 1},
    {"lower_dim": 16, "lower_heads": 3, "boundary_upper_start": 1},
    {"lower_dim": 16, "lower_heads": -1, "boundary_upper_start": 1},
])
def test_invalid_lower_geometry(options):
    with pytest.raises(ValueError, match="lower"):
        NexusExpanseByteCore(dim=32, n_layers=2, **options)


@pytest.mark.parametrize("use_sdpa", [False, True])
def test_projections_only_see_real_boundaries(use_sdpa):
    model = NexusExpanseByteCore(
        dim=32, n_heads=4, n_layers=2, ffn_mult=2, boundary_upper_start=1,
        lower_dim=16, lower_heads=4, boundary_stride_cap=4,
        dropout=0.0, use_sdpa=use_sdpa, untied_readout=True,
    )
    tokens = torch.tensor([list(b"abcdefgh"), list(b"ab.c+d/e")])
    count = int(boundary_mask(tokens, 4).sum())
    seen = []
    hooks = [
        seam.register_forward_pre_hook(lambda _module, inputs: seen.append(inputs[0].shape))
        for seam in (model.boundary_up_proj, model.boundary_down_proj)
    ]
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, features, aux, _ = model.forward_neural(tokens, tokens)
        assert seen == [(count, 16), (count, 32)]
        assert features.shape == (2, 8, 16)
        (logits.float().square().mean() + aux).backward()
    finally:
        for hook in hooks:
            hook.remove()
    assert model.boundary_up_proj.weight.grad.abs().max() > 0
    assert model.boundary_down_proj.weight.grad.abs().max() > 0
    model.calibrate_gates([(tokens, tokens)])
    assert all(torch.isfinite(layer.ffn.tau_eval) for layer in model.layers)
    model.eval()
    cache = model.new_kv_cache()
    cache.rebuild(bytes(tokens[0].tolist()))
    assert cache.kv[0][0].shape == (1, 4, model.max_seq_len, 4)
    assert cache.kv[1][0].shape == (1, 4, 2, 8)
    assert model.fast_weights.forward_delta(features.detach()).shape == logits.shape
