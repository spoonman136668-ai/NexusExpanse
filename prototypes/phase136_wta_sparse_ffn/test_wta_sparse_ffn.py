"""Run: python -m pytest -q -s prototypes/phase136_wta_sparse_ffn"""
import copy
import io
import json
import math
import pytest
import torch
from torch import nn
import torch.nn.functional as F
from wta_sparse_ffn import WTAFFN, projection_flops

@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(136)
            yield
    finally:
        torch.set_num_threads(old)


def make(frac=.1, **kw):
    return WTAFFN(nn.Linear(8, 40), nn.Linear(40, 8), frac, **kw)


@pytest.mark.parametrize('gathered', [False, True])
def test_per_position_activation_and_gradient(gathered):
    m = make(gathered=gathered)
    x = torch.randn(3, 8)
    h = m.activation(m.up(x))
    mask = m.winners(h)
    assert torch.all(mask.sum(-1) == 4)
    assert torch.all(h.masked_fill(~mask, 0).count_nonzero(-1) <= 4)
    saved = []
    hook = m.activation.register_forward_hook(lambda mod, args, out: saved.append(out))
    for row in x:
        m.zero_grad(set_to_none=True)
        y, winners = m(row[None], return_mask=True)
        z = saved[-1]
        z.retain_grad()
        y.square().sum().backward()
        losers = ~winners[0]
        assert torch.count_nonzero(z.grad[0, losers]) == 0
        assert torch.count_nonzero(m.up.weight.grad[losers]) == 0
        assert torch.count_nonzero(m.up.bias.grad[losers]) == 0
        assert torch.count_nonzero(m.down.weight.grad[:, losers]) == 0
        assert torch.count_nonzero(m.up.weight.grad[~losers]) > 0
    hook.remove()


def test_flag_off_and_budget():
    up, down = nn.Linear(8,40), nn.Linear(40,8)
    dense = nn.Sequential(up, nn.GELU(), down)
    m = WTAFFN(up, down, 1., gathered=True)
    x = torch.randn(2, 7, 8)
    assert torch.equal(m(x).detach().contiguous().view(torch.uint8),
                       dense(x).detach().contiguous().view(torch.uint8))
    assert {id(p) for p in m.parameters()} == {id(p) for p in dense.parameters()}
    assert not list(m.buffers())
    sparse = WTAFFN(up, down, .1, homeostasis=True)
    assert sum(p.numel() for p in sparse.parameters()) == sum(p.numel() for p in dense.parameters())
    assert list(dict(sparse.named_buffers())) == ['usage_bias']
    assert sparse.usage_bias.numel() == 40


@pytest.mark.parametrize('gathered', [False,True])
def test_prefix(gathered):
    m = make(gathered=gathered, homeostasis=True).eval()
    x = torch.randn(2, 16, 8)
    y = x.clone(); y[:, 8:] = torch.randn_like(y[:, 8:]) * 100
    before = m.usage_bias.clone()
    assert torch.equal(m(x)[:, :8], m(y)[:, :8])
    assert torch.equal(m(x)[:, :8], m(x[:, :8]))
    assert torch.equal(before, m.usage_bias)


def test_gathered_dense_equivalence():
    a = make(); b = copy.deepcopy(a); b.gathered = True
    x = torch.randn(2, 4, 8)
    ya, ma = a(x, return_mask=True); yb, mb = b(x, return_mask=True)
    assert torch.equal(ma, mb)
    torch.testing.assert_close(ya, yb, atol=1e-6, rtol=1e-6)
    ya.square().sum().backward(); yb.square().sum().backward()
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5)


def test_homeostasis_and_ties():
    m = make(homeostasis=True)
    h = torch.ones(8, 40)
    mask = m.winners(h)
    assert mask[:, :4].all() and not mask[:, 4:].any()
    m.update_homeostasis(mask, rate=.1)
    assert (m.usage_bias[:4] < 0).all() and (m.usage_bias[4:] > 0).all()
    new = m.winners(h)
    assert not (mask & new).any() and (new.sum(-1) == 4).all()
    m.eval(); before = m.usage_bias.clone(); m.update_homeostasis(new)
    assert torch.equal(before, m.usage_bias)
    assert not m.usage_bias.requires_grad


@pytest.mark.parametrize('frac', [0., -1., 1.1, float('nan')])
def test_invalid_fraction(frac):
    with pytest.raises(ValueError): make(frac)


def test_small_fraction_and_zero_winners():
    m = make(.001)
    h = torch.zeros(2,40)
    assert m.k == 1 and (m.winners(h).sum(-1) == 1).all()
    assert h.masked_fill(~m.winners(h),0).count_nonzero() == 0


def test_int8_payload_roundtrip():
    m = make(homeostasis=True)
    state = {n: torch.quantize_per_tensor(p.detach(), .005, 0, torch.qint8)
             for n,p in m.named_parameters()}
    buf = io.BytesIO(); torch.save(state, buf); buf.seek(0)
    restored = torch.load(buf, weights_only=True)
    for n, q in state.items():
        assert torch.equal(q.int_repr(), restored[n].int_repr())
        assert q.q_scale() == restored[n].q_scale()
        assert q.q_zero_point() == restored[n].q_zero_point()
        assert q.dtype == restored[n].dtype
    assert projection_flops(32,120,32,12)['gathered_savings'] == pytest.approx(.45)


class ByteModel(nn.Module):
    def __init__(self, frac):
        super().__init__()
        self.emb = nn.Embedding(256,32)
        self.ffn = WTAFFN(nn.Linear(32,120),nn.Linear(120,32),frac)
        self.head = nn.Linear(32,256)

    def features(self, prefix, current):
        return self.emb(prefix) + self.emb(current)

    def forward(self, prefix, current):
        x = self.features(prefix,current)
        return self.head(x + self.ffn(x))


def data(domain, indices):
    return torch.full_like(indices,65+domain), indices+32, (indices+1+16*domain)%64+32


@torch.no_grad()
def evaluate(m, domain):
    prefix, current, target = data(domain,torch.arange(64))
    return F.cross_entropy(m(prefix,current),target).item()/math.log(2)


@torch.no_grad()
def overlap(m):
    sets, unions = [], []
    for domain in (0,1):
        p,x,_ = data(domain,torch.arange(64))
        h = m.ffn.activation(m.ffn.up(m.features(p,x)))
        mask = m.ffn.winners(h)
        scores = h.masked_fill(~mask,0).abs().mean(0)
        sets.append(set(torch.argsort(scores,descending=True,stable=True)[:12].tolist()))
        unions.append(set(mask.any(0).nonzero().flatten().tolist()))
    def j(a,b): return len(a&b)/len(a|b)
    return j(*sets),j(*unions)


def run_arm(seed, frac):
    torch.manual_seed(seed)
    m = ByteModel(frac)
    g = torch.Generator().manual_seed(seed+1000)
    for domain in (0,1):
        if domain == 1:
            a_before,b_before = evaluate(m,0),evaluate(m,1)
        opt = torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=0)
        for _ in range(120):
            p,x,y = data(domain,torch.randint(64,(64,),generator=g))
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(m(p,x),y).backward(); opt.step()
    a,b = evaluate(m,0),evaluate(m,1)
    j,u = overlap(m)
    return dict(a_before=a_before,a_after=a,b_before=b_before,b_after=b,
                forgetting=a-a_before,final_bpb=(a+b)/2,jaccard=j,union_jaccard=u)


def test_five_seed_continual_learning():
    rows = []
    for seed in (11,23,37,51,79):
        dense,sparse = run_arm(seed,1.),run_arm(seed,.1)
        for arm in (dense,sparse):
            assert all(math.isfinite(v) for v in arm.values())
            assert arm['b_after'] < arm['b_before']
        rows.append(dict(seed=seed,dense=dense,sparse=sparse))
    mean = {arm:{k:sum(r[arm][k] for r in rows)/len(rows) for k in rows[0][arm]}
            for arm in ('dense','sparse')}
    d,s = mean['dense'],mean['sparse']
    gate = (s['forgetting'] <= d['forgetting']-.05 and s['b_after'] <= d['b_after']+.01
            and s['final_bpb'] <= d['final_bpb']+.01 and s['jaccard'] < d['jaccard']
            and all(r['sparse']['forgetting'] <= .01 for r in rows))
    print('PHASE136_RESULT '+json.dumps(dict(rows=rows,mean=mean,pilot_gate=gate),sort_keys=True))
