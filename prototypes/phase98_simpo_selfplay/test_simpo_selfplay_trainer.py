import io
import math
from unittest.mock import patch

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from simpo_selfplay_trainer import (
    AnchorDriftError, BytePair, ByteSimPOLoss, SelfPlayTask, collate_pairs,
    collect_self_play, response_scores, sample_bytes, train_preferences,
)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    # Avoid tiny-test thread oversubscription; restore global test settings.
    old_threads = torch.get_num_threads()
    rng = torch.get_rng_state()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    yield
    torch.set_rng_state(rng)
    torch.set_num_threads(old_threads)


class TinyByteLM(nn.Module):
    """Causal fixture with a simple Markov byte transition matrix and no KV."""
    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(256, 256))
        self.calls = 0

    def forward(self, ids):
        self.calls += 1
        return self.table[ids]


class TinyContextLM(nn.Module):
    """Context-sensitive causal fixture for prefix and autocast tests."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, 16)
        self.head = nn.Linear(16, 256)

    def forward(self, ids):
        return self.head(self.embedding(ids).cumsum(1))


def pair():
    return BytePair(b"q:", b"Y", b"N")


def batch():
    return collate_pairs([pair()], max_bytes=32)


def margin(model):
    b = batch()
    with torch.no_grad():
        return (response_scores(model(b.chosen.input_ids), b.chosen).mean_logp
                - response_scores(model(b.rejected.input_ids), b.rejected).mean_logp).item()


def train(model, opt, batches=None, anchor=lambda m: 1.0, **kwargs):
    return train_preferences(model, opt, batches or [[pair()]],
                             objective=kwargs.pop("objective", ByteSimPOLoss()),
                             fw128=anchor, device="cpu", max_bytes=64, **kwargs)


def test_raw_utf8_masks_first_response_and_padding():
    pairs = [BytePair("é?".encode(), "猫".encode(), b"\x00\xff"),
             BytePair(b"x", b"a", b"bc")]
    b = collate_pairs(pairs, max_bytes=16)
    assert b.chosen.response_mask.tolist() == [[False, False, True, True, True],
                                               [True, False, False, False, False]]
    assert b.chosen.targets[b.chosen.response_mask].tolist() == list("猫".encode()) + [97]
    assert b.rejected.targets[b.rejected.response_mask].tolist() == [0, 255, 98, 99]
    assert b.chosen.input_ids[0, 2].item() == ord('?')


@pytest.mark.parametrize("bad", [(b"", b"a", b"b"), (b"p", b"", b"b"),
                                  (b"p", b"a", b""), (b"p", b"a", b"a"),
                                  ("p", b"a", b"b")])
def test_invalid_pairs(bad):
    with pytest.raises(ValueError):
        BytePair(*bad)


def test_context_overflow_rejected_not_truncated():
    with pytest.raises(ValueError, match="overflow"):
        collate_pairs([BytePair(b"p", b"a", b"long")], max_bytes=3)


def test_prompt_and_padding_exact_zero_loss_and_direct_gradient():
    b = collate_pairs([BytePair(b"abc", b"z", b"q"),
                       BytePair(b"x", b"abcde", b"w")], max_bytes=16).chosen
    logits = torch.randn(*b.targets.shape, 256, requires_grad=True)
    baseline = response_scores(logits, b)
    poisoned = logits.detach().clone()
    poisoned[~b.response_mask] = float("nan")
    poisoned.requires_grad_()
    actual = response_scores(poisoned, b)
    assert torch.equal(actual.mean_logp, baseline.mean_logp)
    assert torch.equal(actual.nll, baseline.nll)
    actual.nll.backward()
    assert torch.count_nonzero(poisoned.grad[~b.response_mask]).item() == 0
    assert torch.isfinite(poisoned.grad).all()


def test_score_length_normalization_and_ce():
    b = collate_pairs([BytePair(b"p", b"a", b"b"),
                       BytePair(b"p", b"aaa", b"bb")], max_bytes=16).chosen
    logits = torch.zeros(*b.targets.shape, 256)
    s = response_scores(logits, b)
    torch.testing.assert_close(s.mean_logp, torch.full((2,), -math.log(256)))
    torch.testing.assert_close(s.nll, torch.tensor(math.log(256)))
    logits[1, 0, ord('a')] = 5.0
    s = response_scores(logits, b)
    expected = F.cross_entropy(logits[b.response_mask], b.targets[b.response_mask])
    torch.testing.assert_close(s.nll, expected)
    assert not torch.isclose(s.nll, -s.mean_logp.mean())


def test_formula_and_both_sides_receive_gradients():
    model = TinyByteLM()
    b = batch()
    objective = ByteSimPOLoss(beta=3, gamma=0.7, lambda_nll=0.2)
    loss = objective(model, b)
    expected = F.softplus(torch.tensor(0.7)) + 0.2 * math.log(256)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert model.table.grad[ord(':'), ord('Y')] < 0
    assert model.table.grad[ord(':'), ord('N')] > 0


def test_no_reference_single_policy_and_no_added_parameters_or_buffers():
    model = TinyByteLM()
    before = tuple((name, id(p), p.numel()) for name, p in model.named_parameters())
    keys = tuple(model.state_dict())
    objective = ByteSimPOLoss()
    assert list(objective.parameters()) == list(objective.buffers()) == []
    # Any attempt to construct another torch module during the loss fails.
    with patch.object(nn.Module, "__init__", side_effect=AssertionError("extra module")):
        objective(model, batch()).backward()
    assert model.calls == 2
    assert tuple((name, id(p), p.numel()) for name, p in model.named_parameters()) == before
    assert tuple(model.state_dict()) == keys
    assert not list(model.buffers())
    # Fixture has no KV; real decoder's cache and allocation require integration.


def test_disabled_exact_loss_gradients_and_update_native_sft():
    a, b = TinyByteLM(), TinyByteLM()
    b.load_state_dict(a.state_dict())
    data = batch()
    opt_a, opt_b = [torch.optim.SGD(m.parameters(), lr=0.1) for m in (a,b)]
    native = lambda m, side: F.cross_entropy(m(side.input_ids)[side.response_mask],
                                             side.targets[side.response_mask])
    loss_a = native(a, data.chosen)
    loss_b = ByteSimPOLoss(simpo_weight=0, lambda_nll=7)(b, data, native_sft=native)
    assert torch.equal(loss_a, loss_b)
    loss_a.backward(); loss_b.backward()
    assert torch.equal(a.table.grad, b.table.grad)
    opt_a.step(); opt_b.step()
    assert torch.equal(a.table, b.table)
    assert a.calls == b.calls == 1
    off = collate_pairs([pair()], max_bytes=32, include_rejected=False)
    assert off.rejected is None
    assert torch.equal(ByteSimPOLoss(simpo_weight=0)(b, off),
                       response_scores(b(off.chosen.input_ids), off.chosen).nll)


def test_margin_increases_on_fixed_fixture():
    model = TinyByteLM()
    opt = torch.optim.SGD(model.parameters(), lr=0.2)
    initial = margin(model)
    report = train(model, opt, [[pair()] for _ in range(12)])
    assert report.steps == 12
    assert margin(model) > initial + 0.5
    assert report.losses[-1] < report.losses[0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_extreme_logits_fp32_bf16(dtype):
    b = batch().chosen
    logits = torch.full((*b.targets.shape, 256), -10000., dtype=dtype)
    logits[..., 0] = 10000.
    logits.requires_grad_()
    s = response_scores(logits, b)
    loss = F.softplus(0.5 - 2 * s.mean_logp).mean() + s.nll
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_bf16_autocast_training():
    model = TinyContextLM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    report = train(model, opt, bf16=True)
    assert report.steps == 1 and math.isfinite(report.losses[0])


def test_nonfinite_response_fails():
    b = batch().chosen
    logits = torch.zeros(*b.targets.shape, 256)
    logits[b.response_mask] = float("nan")
    with pytest.raises(FloatingPointError):
        response_scores(logits, b)


def test_exact_prefix_causality_before_and_after_training():
    model = TinyContextLM()
    ids = torch.tensor([[12, 91, 2, 100, 1], [12, 91, 2, 99, 255]])
    def check():
        with torch.no_grad():
            logits = model(ids)
            assert torch.equal(logits[0, :3], logits[1, :3])
            assert (logits[0, :3] - logits[1, :3]).abs().max().item() == 0.0
    check()
    train(model, torch.optim.SGD(model.parameters(), lr=0.01))
    check()


def test_int8_bit_exact_serialization_of_existing_quantized_payload():
    # Serialization, not a claim that float-to-INT8 quantization is lossless.
    payload = {"weight": torch.arange(-128, 128, dtype=torch.int16).to(torch.int8).reshape(16,16),
               "scale": torch.tensor([0.125, 0.03125], dtype=torch.float32),
               "zero_point": torch.tensor([0, -2], dtype=torch.int32)}
    stream = io.BytesIO()
    torch.save(payload, stream)
    stream.seek(0)
    loaded = torch.load(stream, map_location="cpu", weights_only=True)
    for k, tensor in payload.items():
        assert loaded[k].dtype == tensor.dtype and loaded[k].shape == tensor.shape
        assert torch.equal(loaded[k], tensor)
        assert torch.equal(loaded[k].view(torch.uint8), tensor.view(torch.uint8))


def test_drift_rolls_back_model_and_existing_optimizer_state():
    model = TinyByteLM()
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    train(model, opt)  # initialize moments
    before = model.table.detach().clone()
    opt_before = {k: v.clone() for k, v in opt.state[model.table].items()}
    values = iter([1.0, 1.005, 1.011])
    with pytest.raises(AnchorDriftError):
        train(model, opt, [[pair()], [pair()]], anchor=lambda m: next(values))
    assert torch.equal(model.table, before)
    assert all(torch.equal(v, opt.state[model.table][k]) for k, v in opt_before.items())
    assert model.table.grad is None


def test_drift_exact_boundary_and_nonfinite_rollback():
    model = TinyByteLM()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    values = iter([1.0, 1.01])
    report = train(model, opt, anchor=lambda m: next(values))
    assert report.anchor_after == 1.01
    before = model.table.detach().clone()
    values = iter([1.0, float('nan')])
    with pytest.raises(AnchorDriftError):
        train(model, opt, anchor=lambda m: next(values))
    assert torch.equal(before, model.table)


def test_math_cap_counts_and_bytes_and_prefix_before_mutation():
    model = TinyByteLM()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    math_pair = BytePair(b"q", b"a", b"b", True)
    with pytest.raises(ValueError, match="math share"):
        train(model, opt, [[math_pair], [pair()] * 9])
    with pytest.raises(ValueError, match="math share"):
        train(model, opt, [[pair()] * 9 + [BytePair(b"q", b"a" * 20, b"b", True)]])
    assert model.calls == 0
    assert train(model, opt, [[pair()] * 17 + [math_pair] * 3]).steps == 1


def test_self_play_selects_own_verified_attempts_and_reports_coverage():
    model = TinyByteLM()
    samples = iter([b"N", b"Y", b"Y", b"N", b"Y", b"Y", b"Y", b"Y"])
    def sampler(m, prompt):
        assert m is model and not m.training and not torch.is_grad_enabled()
        return next(samples)
    report = collect_self_play(model, [SelfPlayTask(b"p"), SelfPlayTask(b"q")],
                               sample=sampler, verify=lambda p, y: y == b"Y")
    assert report.pairs == (BytePair(b"p", b"Y", b"N"),)
    assert (report.attempts, report.verifier_passes, report.tasks_without_pair) == (8, 6, 1)
    assert model.training


def test_self_play_verifier_errors_not_converted_to_negatives():
    def bad(p, y):
        raise TimeoutError("infrastructure failure")
    with pytest.raises(TimeoutError):
        collect_self_play(TinyByteLM(), [SelfPlayTask(b"p")], sample=lambda m,p: b"x", verify=bad)


def test_raw_sampler_seed_and_byte_budget():
    model = TinyByteLM()
    def run():
        return sample_bytes(model, b"p", max_new_bytes=4, max_context_bytes=5,
                            device="cpu", generator=torch.Generator().manual_seed(123))
    assert len(run()) == 4 and run() == run()


def test_noncausal_negative_control_detected():
    ids = torch.tensor([[1,2,3], [1,2,4]])
    logits = ids.sum(1)[:, None, None].expand(-1,3,256).float()
    assert (logits[0,:2] - logits[1,:2]).abs().max().item() > 0.0
