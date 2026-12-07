"""CPU controls and matched synthetic byte experiment (not Nexus qualification)."""
import copy
import hashlib
import json
import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from zloss_focal_byte_loss import zloss_focal_byte_loss as loss

SEEDS = (13001, 13002, 13003, 13004, 13005)
ARMS = {'ce': (0., 0.), 'z': (1e-4, 0.), 'zf': (1e-4, .5)}
DOMAINS = ('prose', 'code', 'instruction', 'logic', 'structured', 'math')


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('autocast', [False, True])
def test_flag_off(dtype, autocast):
    x = torch.randn(3, 7, 256, generator=torch.Generator().manual_seed(7)).to(dtype).requires_grad_()
    y = torch.arange(21).reshape(3, 7); y[0, 0] = -100
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
        a = loss(x, y, 0., 0.)
        b = F.cross_entropy(x.reshape(-1, 256), y.flatten())
    assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8) if a.ndim else a.reshape(1).view(torch.uint8), b.reshape(1).view(torch.uint8))
    assert torch.equal(torch.autograd.grad(a, x)[0], torch.autograd.grad(b, x)[0])


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_stability(dtype):
    x = (torch.randn(4, 12, 256, generator=torch.Generator().manual_seed(8))*1000).to(dtype).requires_grad_()
    y = torch.arange(48).reshape(4, 12); y[0, 0] = -100
    with torch.autocast('cpu', dtype=torch.bfloat16):
        v = loss(x, y)
    assert v.dtype == torch.float32 and torch.isfinite(v)
    v.backward()
    assert torch.isfinite(x.grad).all() and not x.grad[0, 0].any()


def test_formula_detached_and_mask():
    x = torch.randn(3, 256, generator=torch.Generator().manual_seed(9), requires_grad=True)
    y = torch.tensor([3, -100, 9]); valid = y != -100
    l = F.log_softmax(x[valid], -1); ce = -l[torch.arange(2), y[valid]]
    expected = ((1-ce.neg().exp()).detach().sqrt()*ce).mean() + 1e-4*x[valid].logsumexp(-1).square().mean()
    actual = loss(x, y)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])
    changed = x.detach().clone(); changed[1] = float('nan')
    assert torch.equal(loss(changed, y), actual.detach())


@pytest.mark.parametrize('z,g', [(-1, 0), (0, -1), (float('nan'), 0), (0, float('inf'))])
def test_invalid_coefficients(z, g):
    with pytest.raises(ValueError):
        loss(torch.zeros(1, 256), torch.zeros(1, dtype=torch.long), z, g)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        loss(torch.zeros(1, 255), torch.zeros(1, dtype=torch.long))
    with pytest.raises(ValueError):
        loss(torch.zeros(1, 256), torch.full((1,), -100, dtype=torch.long))
    with pytest.raises(TypeError):
        loss(torch.zeros(1, 256), torch.zeros(1))
    with pytest.raises(IndexError):
        loss(torch.zeros(1, 256), torch.tensor([256]))


class ByteModel(nn.Module):
    """Causal bigram lookup + trainable common logit offset; no KV cache."""
    def __init__(self, seed):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.table = nn.Parameter(torch.randn(256, 256, generator=gen)*.1)
        self.offset = nn.Parameter(torch.tensor(24.))

    def forward(self, x):
        return self.table[x] + self.offset


def test_no_inference_changes_and_causality():
    m = ByteModel(10); before = copy.deepcopy(m.state_dict())
    keys = tuple(m.state_dict()); count = sum(p.numel() for p in m.parameters())
    gen = torch.Generator().manual_seed(11)
    for _ in range(100):
        x = torch.randint(0, 256, (1, 20), generator=gen)
        y = x.clone(); y[:, 10:] = torch.randint(0, 256, (1, 10), generator=gen)
        a = m(x); b = m(y)
        assert torch.equal(a[:, :10], b[:, :10])
        assert torch.equal(a[:, :10], m(x[:, :10]))
    loss(m(x[:, :-1]), x[:, 1:]).backward()
    assert tuple(m.state_dict()) == keys and count == sum(p.numel() for p in m.parameters())
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items())
    assert not tuple(m.buffers())  # fixture has no cache or stateful inference


def qdq(x):
    """Symmetric per-tensor signed INT8 fake quantization of logits, not weights."""
    scale = x.abs().amax().clamp_min(1e-12)/127
    return (x/scale).round().clamp(-127, 127).to(torch.int8).float()*scale


def test_controlled_offset_reduction():
    # CE is shift invariant; a large common offset is a deliberately isolated control.
    gen = torch.Generator().manual_seed(12)
    base = torch.randn(64, 256, generator=gen)*2
    y = base.argmax(-1)
    outcomes = []
    for z in (0., 1e-4):
        offset = nn.Parameter(torch.tensor(40.))
        opt = torch.optim.Adam([offset], lr=.2)
        for _ in range(240):
            opt.zero_grad(); loss(base+offset, y, z, 0.).backward(); opt.step()
        with torch.no_grad():
            x = base+offset; q = qdq(x)
            outcomes.append((x.abs().max().item(), (q-x).abs().mean().item()))
    assert outcomes[1][0] < outcomes[0][0]*.5
    assert outcomes[1][1] < outcomes[0][1]*.5
    print('OFFSET_CONTROL', json.dumps(outcomes))


def corpus(seed, split):
    # Synthetic one-step conditional distributions, NOT real six-domain text.
    # Independent train/eval generators, disjoint sampled records by construction
    # of split IDs; overlapping byte pairs intentional for bigram generalization.
    gen = torch.Generator().manual_seed(seed*10+split)
    out = []
    for d in range(6):
        n = (512 if d < 5 else 256) if split == 0 else 256
        x = torch.randint(32+d*12, 44+d*12, (n,), generator=gen)
        choice = torch.rand(n, generator=gen)
        y = torch.where(choice < .75, 32+(x*3+d)%90, 32+(x*7+d+1)%90)
        out.append((x, y))
    return out


@torch.no_grad()
def metrics(model, data):
    rows = []
    for x, y in data:
        logits = model(x); q = qdq(logits)
        bpb = F.cross_entropy(logits, y).item()/math.log(2)
        qbpb = F.cross_entropy(q, y).item()/math.log(2)
        conf, pred = logits.softmax(-1).max(-1); correct = pred.eq(y).float()
        ece = 0.
        for i in range(15):
            mask = (conf >= i/15) & ((conf < (i+1)/15) if i < 14 else (conf <= 1))
            if mask.any():
                ece += mask.float().mean().item()*abs(correct[mask].mean().item()-conf[mask].mean().item())
        rows.append(dict(bpb=bpb, int8_bpb=qbpb, drift=qbpb-bpb, ece=ece,
                         max_logit=logits.abs().max().item(), q_mae=(q-logits).abs().mean().item()))
    return rows


def comparison(seed):
    train, heldout = corpus(seed, 0), corpus(seed, 1)
    # ASCII input and target each represent exactly one UTF-8 byte.
    share = len(train[-1][0])/sum(len(x) for x, y in train)
    assert share <= .15
    x = torch.cat([a for a,b in train]); y = torch.cat([b for a,b in train])
    gen = torch.Generator().manual_seed(seed+200000)
    batches = [torch.randint(len(x), (256,), generator=gen) for _ in range(240)]
    base = ByteModel(seed)
    result = {}
    for arm, coeff in ARMS.items():
        model = copy.deepcopy(base); opt = torch.optim.Adam(model.parameters(), lr=.04)
        for idx in batches:
            opt.zero_grad(); v = loss(model(x[idx]), y[idx], *coeff)
            assert torch.isfinite(v); v.backward(); opt.step()
        result[arm] = metrics(model, heldout)
    return dict(seed=seed, math_share=share, arms=result)


@pytest.mark.parametrize('seed', SEEDS)
def test_three_arm_cpu_comparison(seed):
    result = comparison(seed)
    assert set(result['arms']) == set(ARMS)
    for rows in result['arms'].values():
        assert len(rows) == len(DOMAINS)
        assert all(math.isfinite(v) for row in rows for v in row.values())
    print('COMPARISON', json.dumps(result, sort_keys=True))
