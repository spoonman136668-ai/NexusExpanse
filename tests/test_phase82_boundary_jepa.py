import io

import pytest
import torch

from benchmarks.gate17_gpu_scaling_harness import loss_for
from nexus_expanse.boundary_jepa import BoundaryJEPA, dense_pairs, inference_backbone, training_bundle
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified


def core(**options):
    return NexusExpanseByteCore(n_layers=4, dim=32, n_heads=4, ffn_mult=2, ffn_kind="dense",
                               max_seq_len=16, dropout=0., enable_skip=False, use_sdpa=True, **options)


def test_pairs_use_structural_delimiters_and_short_stride_with_padding():
    tokens = torch.tensor([[97, 32, 119, 46, 120, 32], [0, 1, 2, 3, 32, 32], [1, 32, 32, 32, 32, 32]])
    keep = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    hidden = torch.arange(18).reshape(3, 6, 1).float()
    source, target = dense_pairs(hidden, tokens, keep)
    assert source[:, 0].tolist() == [0, 1, 6]
    assert target[:, 0].tolist() == [1, 3, 9]


def test_predictor_targets_stop_gradient_and_normalization():
    objective = BoundaryJEPA(core(), .05)
    source = torch.randn(4, 32, requires_grad=True)
    target = torch.randn(4, 32, requires_grad=True)
    expected = 1 - torch.nn.functional.cosine_similarity(
        objective.predictor(source), torch.nn.functional.layer_norm(target, (32,)), dim=-1)
    loss = objective.cosine_loss(source, target)
    assert torch.allclose(loss, expected.mean())
    loss.backward()
    assert source.grad.abs().sum() > 0 and target.grad is None
    assert all(parameter.grad is not None for parameter in objective.predictor.parameters())


@pytest.mark.parametrize("boundary", [-1, 2])
def test_training_objective_preserves_forward_and_reaches_backbone(boundary):
    model = core(boundary_upper_start=boundary)
    model.grad_checkpoint = True
    before = torch.random.get_rng_state()
    objective = training_bundle(model, .05)
    assert torch.equal(torch.random.get_rng_state(), before)
    batch = torch.tensor([[97, 32, 98, 46, 81, 98], [0, 255, 128, 195, 169, 31], [0, 1, 2, 3, 4, 5]])
    keep = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool)
    base = model.forward_neural(batch[:, :-1])[0]
    output, _, lookahead, pairs = objective.training_features(batch[:, :-1], keep)
    assert torch.equal(output[0], base)
    assert pairs == 3
    lookahead.backward()
    assert objective.predictor[0].weight.grad.abs().sum() > 0
    assert model.layers[-1].attn.in_proj_weight.grad.abs().sum() > 0
    objective.zero_grad()
    objective.eval()
    with objective.predictor.register_forward_pre_hook(lambda *_: pytest.fail("predictor entered inference")):
        assert torch.equal(loss_for(objective, batch, keep, "fp32", torch.device("cpu")),
                           loss_for(model, batch, keep, "fp32", torch.device("cpu")))


@pytest.mark.parametrize("boundary", [-1, 2])
def test_export_strips_predictor_and_preserves_exact_cache(boundary):
    model = core(boundary_upper_start=boundary)
    objective = training_bundle(model, .05)
    assert training_bundle(model, 0.) is model
    assert any(k.startswith("predictor.") for k in objective.state_dict())
    runtime = NexusExpanseUnified(inference_backbone(objective), CompactBigram.restore(b"BG01"))
    raw, checks = snapshot_checks(runtime, snapshot_quant="int8")
    assert checks["exact_state"] and not any(checks["parity"].values())
    payload = torch.load(io.BytesIO(raw), weights_only=True)
    assert not any("predictor" in k or "jepa" in k for k in payload["backbone"])
    assert not any("jepa" in k for k in payload["config"])

    a = NexusExpanseUnified.restore(raw)
    # BoundaryKVCache deliberately keeps one exact geometry for both switches.
    b = NexusExpanseUnified.restore(raw, fast_decode=True, fast_kv_cache=True)
    for byte in bytes(range(24)) + b"\xff\x00":
        ordinary, fast = a.step(byte, adapt=False).mixed, b.step(byte, adapt=False).mixed
        if boundary >= 0:
            assert torch.equal(ordinary, fast)
    assert a.stream.tensor_bytes == b.stream.tensor_bytes
    assert a.snapshot(snapshot_quant="int8") == NexusExpanseUnified.restore(
        a.snapshot(snapshot_quant="int8")).snapshot(snapshot_quant="int8")
