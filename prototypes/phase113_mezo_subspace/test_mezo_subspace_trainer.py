import math

import pytest
import torch
from torch import nn

from mezo_subspace_trainer import Block, MeZO, byte_bpb, exact_match_loss, utf8

SEEDS = (11, 23, 37, 53, 71)


class ByteFixture(nn.Module):
    """Fixed causal features and upper readout; no attention/KV allocation."""
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(1, 256, bias=True)
        with torch.no_grad():
            self.down.weight.zero_()
            self.down.bias.fill_(-6.)
            self.down.bias[120] = 0.
            self.down.bias[121] = 0.4
        self.eval()

    def forward(self, ids):
        # Distinct uppercase contexts share a feature; lowercase anchor does not.
        f = ((ids >= 65) & (ids <= 90)).float() * (ids % 7 + 1).float() / 7
        return self.down(f.unsqueeze(-1))


@pytest.fixture(autouse=True)
def no_autograd(monkeypatch):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    def forbidden(*args, **kwargs):
        pytest.fail('autograd invoked')
    monkeypatch.setattr(torch.Tensor, 'backward', forbidden)
    monkeypatch.setattr(torch.autograd, 'backward', forbidden)
    monkeypatch.setattr(torch.autograd, 'grad', forbidden)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def trainer(model, **kwargs):
    return MeZO(model, (Block('down.weight', 120, 122),), **kwargs)


def test_replay_and_isolation():
    model = ByteFixture()
    t = trainer(model, eps=.02, chunk=1)
    original = {n: p.clone() for n, p in model.named_parameters()}
    pointers = {n: p.data_ptr() for n, p in model.named_parameters()}
    # Nonzero values exercise floating-point restoration rather than zero only.
    with torch.no_grad():
        model.down.weight[120:122].fill_(.73)
        original['down.weight'].copy_(model.down.weight)
    rng = torch.random.get_rng_state().clone()
    t.perturb(17, .02)
    plus = model.down.weight.clone()
    t.perturb(17, -.04)
    t.perturb(17, .02)
    assert (model.down.weight - original['down.weight']).abs().max() <= 1e-6
    t.perturb(17, .02)
    torch.testing.assert_close(model.down.weight, plus, rtol=0, atol=1e-6)
    t.perturb(17, -.02)
    assert torch.equal(torch.random.get_rng_state(), rng)
    count = 0
    def objective(m):
        nonlocal count
        count += 1
        assert not torch.is_grad_enabled()
        assert all(p.grad is None for p in m.parameters())
        return byte_bpb(m, torch.tensor([[65, 120]]))
    receipt = t.step(objective, 13)
    assert count == receipt.forward_evaluations == 2
    assert receipt.projected == (receipt.plus - receipt.minus) / (.04)
    assert all(p.grad is None for p in model.parameters())
    assert pointers == {n: p.data_ptr() for n, p in model.named_parameters()}
    assert torch.equal(model.down.weight[:120], original['down.weight'][:120])
    assert torch.equal(model.down.weight[122:], original['down.weight'][122:])
    assert torch.equal(model.down.bias, original['down.bias'])
    assert not any(isinstance(v, torch.Tensor) for v in vars(t).values())


@pytest.mark.parametrize('fail_at', [1, 2])
def test_objective_failure_restores(fail_at):
    model = ByteFixture()
    t = trainer(model)
    base = model.down.weight.clone()
    calls = 0
    def fail(_):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            return float('nan')
        return 1.
    with pytest.raises(ValueError, match='nonfinite'):
        t.step(fail, 3)
    torch.testing.assert_close(model.down.weight, base, atol=1e-6, rtol=0)


def test_fail_closed():
    model = ByteFixture()
    with pytest.raises(ValueError, match='overlapping'):
        MeZO(model, (Block('down.weight', 0, 3), Block('down.weight', 2, 4)))
    model.down.weight.grad = torch.zeros_like(model.down.weight)
    with pytest.raises(ValueError, match='gradient'):
        trainer(model)
    model.down.weight.grad = None
    model.bfloat16()
    with pytest.raises(ValueError, match='FP32'):
        trainer(model)


@torch.no_grad()
def test_prefix_and_int8_fixture():
    model = ByteFixture()
    before = sum(p.numel() for p in model.parameters())
    buffers = tuple(model.named_buffers())
    t = trainer(model)
    t.step(lambda m: byte_bpb(m, torch.tensor([[65, 120]])), 44)
    assert sum(p.numel() for p in model.parameters()) == before
    assert tuple(model.named_buffers()) == buffers == ()  # no KV in this fixture
    rng = torch.Generator().manual_seed(113)
    for _ in range(100):
        ids = torch.randint(0, 256, (1, 19), generator=rng)
        assert (model(ids)[:, :9] - model(ids[:, :9])).abs().max().item() == 0.0
    # Fixed dyadic quantizer: code replay, not lossless float quantization.
    scale = 2.**-5
    def pack(x):
        return (x / scale).round().clamp(-128, 127).to(torch.int8)
    codes = torch.arange(-128, 128, dtype=torch.int16).to(torch.int8)
    assert torch.equal(pack(codes.float() * scale), codes)
    for p in model.parameters():
        q = pack(p)
        assert torch.equal(pack(q.float() * scale), q)
    assert utf8('é🙂').tolist() == list('é🙂'.encode('utf-8'))


@pytest.mark.parametrize('kind', ['bpb', 'reward'])
@torch.no_grad()
def test_five_seed_adaptation(kind):
    train = torch.tensor([[c, 120] for c in range(65, 78)])
    held = torch.tensor([[c, 120] for c in range(78, 91)])
    anchor = torch.tensor([[c, 121] for c in range(97, 123)])
    def score(m, data):
        if kind == 'bpb':
            return byte_bpb(m, data)
        return exact_match_loss(m, data[:, :1], data[:, 1:])
    wins, gains = 0, []
    for seed in SEEDS:
        adapted, control = ByteFixture(), ByteFixture()
        initial = float(score(adapted, held))
        initial_anchor = float(byte_bpb(adapted, anchor))
        a = trainer(adapted, eps=.5, lr=.25)
        b = trainer(control, eps=.5, lr=.25)
        rng = torch.Generator().manual_seed(seed)
        for _ in range(64):
            s = int(torch.randint(0, 2**31, (), generator=rng))
            a.step(lambda m: score(m, train), s)
            b.step(lambda m: score(m, train), s, random_control=True)
        final, random_final = float(score(adapted, held)), float(score(control, held))
        drift = float(byte_bpb(adapted, anchor)) - initial_anchor
        wins += final < random_final
        gains.append(initial - final)
        print(f'{kind} seed={seed} start={initial:.6f} mezo={final:.6f} '
              f'random={random_final:.6f} anchor_drift={drift:.6f}')
        assert drift <= .01
        assert all(p.grad is None for p in adapted.parameters())
    assert wins >= 4
    assert min(gains) > .1
