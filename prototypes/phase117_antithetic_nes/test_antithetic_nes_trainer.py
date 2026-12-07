import io
import time

import pytest
import torch
from torch import nn

from antithetic_nes_trainer import AntitheticNES, pack_int8, unpack_int8, utf8_bytes


class ByteModel(nn.Module):
    """Synthetic causal readout; no cache and no donor."""
    def __init__(self):
        super().__init__()
        self.upper = nn.Linear(8, 256, bias=False)
        with torch.no_grad():
            self.upper.weight.fill_(-8)
            self.upper.weight[65:73].zero_()
        self.eval()

    def forward(self, ids):
        # Per-position computation keeps exact prefix parity on CPU.
        x = torch.nn.functional.one_hot(ids % 8, 8).float()
        return torch.stack([self.upper(x[:, t]) for t in range(ids.shape[1])], 1)


def setup(seed=0, **kwargs):
    m = ByteModel()
    idx = torch.arange(65*8, 73*8)
    x = utf8_bytes("abcdefgh").view(8, 1)
    y = 65 + x[:, 0] % 8
    # Actual discrete one-byte exact match, not cross entropy.
    def reward():
        assert not torch.is_grad_enabled()
        return (m(x)[:, -1].argmax(-1) == y).float().mean().item()
    # Synthetic protected anchor uses untouched output columns for inputs
    # outside the selected subspace in a separate test; this smoke uses a
    # constant anchor to isolate optimizer behavior, not retention.
    t = AntitheticNES(m, "upper.weight", idx, lambda: 1., seed=seed, **kwargs)
    return m, t, reward


def test_no_grad_and_parameter_identity(monkeypatch):
    m, t, reward = setup()
    def fail(*a, **k):
        pytest.fail("autograd invoked")
    monkeypatch.setattr(torch.Tensor, "backward", fail)
    monkeypatch.setattr(torch.autograd, "backward", fail)
    monkeypatch.setattr(torch.autograd, "grad", fail)
    before = [(id(p), p.numel()) for p in m.parameters()]
    original = m.upper.weight.detach().clone()
    result = t.step(reward)
    assert result.reward_calls == 17 and result.accepted
    assert before == [(id(p), p.numel()) for p in m.parameters()]
    assert all(p.grad is None for p in m.parameters())
    assert torch.equal(original[:65], m.upper.weight[:65])
    assert torch.equal(original[73:], m.upper.weight[73:])
    assert not hasattr(m, "cache") and not list(m.buffers())


def test_exact_antithetic_and_restore():
    m, t, _ = setup(population=3)
    with torch.no_grad():
        m.upper.weight[65:73].fill_(0.125)
    before = m.upper.weight.detach().clone()
    seen = []
    def reward():
        seen.append(m.upper.weight.detach().clone())
        return 0.
    t.step(reward)
    for i in range(0, 6, 2):
        torch.testing.assert_close((seen[i] + seen[i+1])/2, before, atol=1e-6, rtol=0)
    assert torch.equal(m.upper.weight, before)


def test_guard_and_exception_restore():
    m, t, reward = setup(population=4)
    before = m.upper.weight.detach().clone()
    t.anchor = lambda: 1.011
    assert not t.step(reward).accepted
    assert torch.equal(m.upper.weight, before)
    state = t.rng.getstate()
    def fail():
        raise RuntimeError("verifier failed")
    with pytest.raises(RuntimeError):
        t.step(fail)
    assert torch.equal(m.upper.weight, before) and state == t.rng.getstate()
    t.anchor = lambda: float("nan")
    with pytest.raises(ValueError):
        t.step(reward)
    assert torch.equal(m.upper.weight, before)


def test_fixed_anchor_cumulative_drift():
    m, t, reward = setup()
    t.anchor = lambda: 1.009
    assert t.step(reward).accepted
    previous = m.upper.weight.detach().clone()
    t.anchor = lambda: 1.018
    assert not t.step(reward).accepted
    assert torch.equal(previous, m.upper.weight)


@pytest.mark.parametrize("mode", ["raw", "rank", "zscore"])
def test_seed_replay_and_ties(mode):
    a, ta, ra = setup(42, shaping=mode)
    b, tb, rb = setup(42, shaping=mode)
    for _ in range(3):
        assert ta.step(ra) == tb.step(rb)
    assert torch.equal(a.upper.weight, b.upper.weight)
    assert AntitheticNES._shape([0., 0.], mode) == [0., 0.]


def test_prefix_and_int8_roundtrip():
    m, t, reward = setup()
    t.step(reward)
    with torch.no_grad():
        g = torch.Generator().manual_seed(22)
        for _ in range(100):
            x = torch.randint(0, 256, (2, 12), generator=g)
            assert torch.equal(m(x)[:, :7], m(x[:, :7]))
        q, s = pack_int8(m.upper.weight)
        f = io.BytesIO()
        torch.save((q, s), f)
        f.seek(0)
        q2, s2 = torch.load(f, weights_only=True)
        q3, s3 = pack_int8(unpack_int8((q2, s2)))
        assert torch.equal(q, q2) and torch.equal(s, s2)
        assert torch.equal(q, q3) and torch.equal(s, s3)


def test_reject_preexisting_grad_and_invalid_indices():
    m, t, reward = setup()
    m.upper.weight.grad = torch.zeros_like(m.upper.weight)
    with pytest.raises(ValueError):
        t.step(reward)
    m.upper.weight.grad = None
    with pytest.raises(ValueError):
        AntitheticNES(m, "upper.weight", torch.tensor([1, 1]), lambda: 0.)


# Fixed before running: 120 verifier calls/arm/seed, same synthetic task,
# sigma=.25, lr=.1, NES P=7, five seeds, no tuning based on results.
@pytest.mark.parametrize("seed", range(5))
def test_matched_budget_smoke(seed):
    results = {}
    for method in ("nes", "mezo", "random"):
        m, t, reward = setup(seed, population=7)
        with torch.no_grad():
            initial = reward()
        calls = 0
        start = time.perf_counter()
        for _ in range(8 if method == "nes" else 40):
            step = t.step(reward, method=method)
            assert step.accepted
            calls += step.reward_calls
        with torch.no_grad():
            final = reward()
        assert calls == 120 and 0 <= final <= 1
        results[method] = (initial, final, round(time.perf_counter()-start, 4))
    print(f"seed={seed} {results}")
    # No superiority assertion: this is a smoke comparison, not a promotion gate.


def test_real_bpb_anchor_rejects_harmful_update():
    m = ByteModel()
    x = utf8_bytes("a").view(1, 1)
    # Protect output A, reward an incompatible output B at the same input.
    with torch.no_grad():
        m.upper.weight[65, 1] = 0.001
    def anchor():
        return (-m(x)[0, 0].log_softmax(0)[65] / torch.log(torch.tensor(2.))).item()
    def reward():
        return float(m(x)[0, 0].argmax().item() == 66)
    t = AntitheticNES(m, "upper.weight", torch.tensor([66*8+1]), anchor,
                      seed=0, sigma=.5, lr=1., population=8)
    before = m.upper.weight.detach().clone()
    result = t.step(reward)
    assert result.nonzero_pairs > 0 and result.reward == 1.
    assert result.anchor > t.anchor_base + .01 and not result.accepted
    assert torch.equal(m.upper.weight, before)
