import copy

import pytest
import torch
from torch.nn import functional as F

from benchmarks.prefix_causality_dev import run_boundary
from nexus_expanse.cli import default_model, parser
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.stem_qualification import calibration_metrics
from nexus_expanse.stem_spec_brake import (
    StemHead, attach_head, decode, fit_calibration, freeze_for_head, observe,
)
from nexus_expanse.unified import NexusExpanseUnified


def core(seed=93, **kwargs):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return NexusExpanseByteCore(dim=32, n_layers=3, n_heads=4, lower_dim=16,
                                   lower_heads=4, boundary_upper_start=1,
                                   boundary_stride_cap=3, max_seq_len=8, ffn_mult=2,
                                   dropout=0., **kwargs).eval()


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("fast", (False, True))
@pytest.mark.parametrize("k", (4, 5, 6))
@pytest.mark.parametrize("prompt", (b"a.b", b"long . prompt!"))
def test_exact_greedy_60_reference_cases(seed, fast, k, prompt):
    model = core(seed)
    attach_head(model)
    baseline = model.new_kv_cache(fast_kv_cache=fast)
    candidate = model.new_kv_cache(fast_kv_cache=fast)
    with forbid_donor_forward() as guard:
        logits = baseline.rebuild(prompt)
        expected = bytearray()
        for _ in range(12):
            byte = int(logits.argmax())
            expected.append(byte)
            logits = baseline.append(byte)
        output, stats = decode(candidate, prompt, 12, k=k)
        assert output == bytes(expected)
        assert candidate.tensor_bytes == baseline.tensor_bytes
        assert candidate.position == baseline.position
        assert tuple(candidate.boundary_positions) == tuple(baseline.boundary_positions)
        assert torch.equal(candidate.upper_hidden, baseline.upper_hidden)
        assert all(torch.equal(a, b) for pair, other in zip(candidate.kv, baseline.kv, strict=True)
                   for a, b in zip(pair, other, strict=True))
        assert torch.equal(candidate.append(123), baseline.append(123))
        assert stats["drafted"] >= stats["accepted"]
        assert guard.donor_forward_calls == 0


def test_base_isolation_and_flag_off():
    base = core()
    model = copy.deepcopy(base)
    tokens = torch.tensor([list(b"a.bcd ef")])
    raw, _ = model.forward_neural(tokens)[:2]
    head = attach_head(model)
    assert sum(p.numel() for p in StemHead(768).parameters()) == 196961
    assert torch.equal(raw, model.forward_neural(tokens)[0])
    head = freeze_for_head(model)
    cache = model.new_kv_cache()
    lower, target, rms = observe(cache, 65)
    pred = head(lower)
    loss = F.cross_entropy(pred[None], torch.tensor([66]))
    loss = loss + head.error_logits(pred, target, rms).square()
    loss.backward()
    assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith("stem_head."))
    torch.optim.AdamW(head.parameters(), lr=.01).step()
    assert all(torch.equal(v, model.state_dict()[n]) for n, v in base.state_dict().items())
    actual = model.forward_neural(tokens)[0]
    assert torch.equal(raw, actual)
    assert torch.equal(F.cross_entropy(raw[:, :-1].reshape(-1, 256), tokens[:, 1:].flatten()),
                       F.cross_entropy(actual[:, :-1].reshape(-1, 256), tokens[:, 1:].flatten()))
    args = parser().parse_args(["generate", "--snapshot", "x", "--prompt-text", "a"])
    assert not args.stem_draft_head and args.speculative_draft_k == 0 and not args.epistemic_brake


def test_legacy_and_head_int8_round_trip():
    runtime = NexusExpanseUnified(core(), default_model().reader.counts)
    old = runtime.snapshot(snapshot_quant="int8")
    restored = NexusExpanseUnified.restore(old)
    assert not hasattr(restored.backbone, "stem_head")
    assert restored.snapshot(snapshot_quant="int8") == old
    attach_head(restored.backbone)
    raw = restored.snapshot(snapshot_quant="int8")
    new = NexusExpanseUnified.restore(raw, fast_kv_cache=True)
    assert new.snapshot(snapshot_quant="int8") == raw
    a, b = restored.backbone.new_kv_cache(), new.backbone.new_kv_cache()
    # Compare canonical INT8-restored state, not prequantization auxiliary weights.
    other = NexusExpanseUnified.restore(raw)
    first = decode(other.stream, b"abc.", 10, k=4)
    second = decode(new.stream, b"abc.", 10, k=4)
    assert first == second
    assert a.tensor_bytes == b.tensor_bytes


@pytest.mark.parametrize("method", ("platt", "isotonic", "temperature"))
def test_calibration_sanity(method):
    head = StemHead(16)
    x = torch.linspace(-4, 4, 128)
    y = (x > 0).float()
    fit_calibration(head, x[::2], y[::2], method)
    p = head.error_probability(x[1::2])
    metrics = calibration_metrics(p, y[1::2])
    assert metrics["auroc"] >= .95
    assert 0 <= metrics["ece_15"] <= .2
    assert torch.isfinite(p).all()


def test_native_prefix_gate():
    report = run_boundary()
    assert report["seeds"] == 100 and report["max_diff"] == 0.0 and not report["fails"]


def test_head_enabled_prefix():
    model = core(stem_draft_head=True)
    raw = torch.tensor([list(b"a.bcd ef")])
    full = model.forward_neural(raw)[0]
    for n in range(1, raw.shape[1]):
        assert torch.equal(full[:, :n], model.forward_neural(raw[:, :n])[0])
