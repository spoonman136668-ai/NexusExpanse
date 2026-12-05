import json
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from benchmarks.gate17_gpu_scaling_harness import Geometry, goldilocks_groups, select_training_rows
from nexus_expanse.cli import default_model, parser
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.goldilocks import Goldilocks
from nexus_expanse.unified import NexusExpanseUnified


def core(enabled=True, *, use_sdpa=True):
    torch.manual_seed(74)
    return NexusExpanseByteCore(dim=32, lower_dim=24, n_layers=4, n_heads=4,
                               ffn_mult=2, max_seq_len=16, enable_skip=False, dropout=0.0,
                               boundary_upper_start=1, boundary_stride_cap=4, use_sdpa=use_sdpa,
                               upper_value_residual=enabled)


@pytest.mark.parametrize("use_sdpa", [False, True])
def test_residual_gradients_with_checkpointing_and_autocast(use_sdpa):
    model = core(use_sdpa=use_sdpa)
    control = core(False, use_sdpa=use_sdpa)
    assert "v_res_logit" not in control.state_dict()
    assert all(torch.equal(tensor, model.state_dict()[name]) for name, tensor in control.state_dict().items())
    assert model.v_res_logit.shape == (2,)
    torch.testing.assert_close(model.v_res_logit.sigmoid(), torch.full((2,), 0.2))
    model.grad_checkpoint = True
    data = torch.tensor([list(b"ab:cd,efgh."), list(b"abcdefghijk")])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = model.forward_neural(data)[0]
    result.float().square().mean().backward()
    assert model.v_res_logit.grad.isfinite().all() and torch.count_nonzero(model.v_res_logit.grad) == 2
    assert model.layers[1].attn.in_proj_weight.grad.isfinite().all()
    with pytest.raises(ValueError, match="at least two"):
        NexusExpanseByteCore(n_layers=2, boundary_upper_start=1, upper_value_residual=True)


@torch.inference_mode()
def test_cache_stores_the_mixed_values_with_no_extra_tensors():
    model = core().eval()
    cache = model.new_kv_cache(fast_kv_cache=True)
    values = []

    def record(layer):
        def hook(_module, _args, result):
            attention = layer.attn
            qkv = F.linear(result, attention.in_proj_weight, attention.in_proj_bias)
            values.append(qkv.unflatten(-1, (3, attention.num_heads, -1)).unsqueeze(3).unbind(1)[2])
        return hook

    hooks = [layer.attn_norm.register_forward_hook(record(layer)) for layer in model.layers[1:]]
    try:
        cache.append(32)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(values) == 3 and torch.equal(cache.kv[1][1], values[0])
    for index, alpha in enumerate(model.v_res_logit.sigmoid(), 2):
        own = values[index - 1]
        assert not torch.equal(own, values[0])
        assert torch.equal(cache.kv[index][1], torch.lerp(own, values[0], alpha))
    reference = core(False).eval().new_kv_cache()
    reference.append(32)
    assert cache.tensor_bytes == reference.tensor_bytes
    assert [t.shape for pair in cache.kv for t in pair] == [t.shape for pair in reference.kv for t in pair]


def test_goldilocks_ranks_blocks_without_grad_and_updates_only_the_band():
    policy = Goldilocks(2)
    scores = torch.tensor([4., 8., 1., 6., 2., 5., 7., 0., 3., 9.])
    chosen = policy.select(scores, [5])
    assert scores[chosen].tolist() == [4., 8., 6., 5., 7.]
    assert policy.select(torch.ones(6), [3]).tolist() == [2, 3, 4]
    with pytest.raises(ValueError, match="fewer blocks"):
        Goldilocks(2, 0.60, 0.80).band(5)
    model = core()
    batch = torch.randint(0, 256, (10, 9))
    keep = torch.ones_like(batch[:, 1:], dtype=torch.bool)
    keep[0, 2:] = False
    called = []
    saved = model.forward_neural

    def watched(tokens):
        called.append((len(tokens), torch.is_grad_enabled()))
        return saved(tokens)

    model.forward_neural = watched
    measured = policy.score(model, batch, keep)
    assert not measured.requires_grad
    row = saved(batch[:1, :-1])[0]
    expected = F.cross_entropy(row[keep[:1]], batch[:1, 1:][keep[:1]])
    torch.testing.assert_close(measured[0], expected)
    called.clear()
    selected = policy.select(measured, [5])
    selected_batch = batch[selected]
    model.forward_neural(selected_batch[:, :-1])[0].square().mean().backward()
    assert called == [(5, True)] and model.v_res_logit.grad is not None


def test_goldilocks_domain_budget_respects_actual_short_blocks():
    policy = Goldilocks(2)
    geometry = Geometry(74, 32, 8, 1, 2, 10, 2)
    model = core()
    partial = {"math": bytes(range(30)), "code": b"xy", "prose": b"forests overlooking the bay." * 8}
    groups = goldilocks_groups(partial, geometry, "all")
    selected = select_training_rows(model, partial, geometry, 0, groups, policy, "fp32", torch.device("cpu"))
    byte_counts = [(raw is partial["math"], min(geometry.context + 1, len(raw) - block * geometry.context))
                   for raw, block in selected]
    assert len(selected) == 30
    assert 100 * sum(size for math, size in byte_counts if math) <= 15 * sum(size for _, size in byte_counts)


def test_cli_train_export_value_residual_and_goldilocks(tmp_path):
    fit, check = tmp_path / "fit", tmp_path / "check"
    fit.write_bytes(b"The fir shelters the coast.\n" * 8)
    check.write_bytes(b"The maple shades the cove.\n" * 8)
    snapshot = tmp_path / "model.pt"
    base = [sys.executable, "-m", "nexus_expanse.cli"]
    args = parser().parse_args(["train", "--directory", "out", "--train-file", "fit"])
    assert not args.upper_value_residual and args.goldilocks_pool_mult == 1
    run = tmp_path / "run"
    subprocess.run([
        *base, "train", "--device", "cpu", "--train-file", str(fit), "--eval-file", str(check),
        "--directory", str(run), "--dim", "32", "--context", "8", "--layers", "4", "--lower-dim", "24",
        "--epochs", "1", "--steps-per-epoch", "2", "--batch-per-domain", "2", "--eval-blocks", "2",
        "--grad-accum", "2", "--boundary-upper-start", "1", "--upper-value-residual",
        "--goldilocks-pool-mult", "2", "--snapshot-quant", "int8", "--save-snapshot", str(snapshot),
    ], check=True, capture_output=True)
    receipt = json.loads((run / "gate17.json").read_text())
    assert receipt["identity"]["goldilocks"] == dict(pool_mult=2, low_pct=0.4, high_pct=0.9)
    raw = snapshot.read_bytes()
    restored = NexusExpanseUnified.restore(raw, fast_kv_cache=True)
    assert restored.backbone.upper_value_residual
    assert "goldilocks" not in str(restored._config())
    assert restored.snapshot(snapshot_quant="int8") == raw
    report = json.loads(subprocess.check_output([*base, "verify", "--snapshot", str(snapshot)]))
    assert report["exact_state"] and report["donor_forward_calls"] == 0


def test_warm_start_adds_only_the_residual_gate():
    from benchmarks.gate17_gpu_scaling_harness import initialize_from_snapshot

    source = NexusExpanseUnified(core(False), default_model().reader.counts)
    target = core()
    initialize_from_snapshot(target, source)
    assert all(torch.equal(tensor, target.state_dict()[name])
               for name, tensor in source.backbone.state_dict().items())
    torch.testing.assert_close(target.v_res_logit.sigmoid(), torch.full((2,), 0.2))
