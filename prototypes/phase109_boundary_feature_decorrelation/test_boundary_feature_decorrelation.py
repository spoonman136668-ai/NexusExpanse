import copy
import math
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from boundary_feature_decorrelation import boundary_terms, effective_rank, training_loss


class TinyByteTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        d = 24
        self.emb = nn.Embedding(256, d)
        self.qkv = nn.Linear(d, 3*d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256)

    def forward(self, x):
        h = self.emb(x)
        q, k, v = self.qkv(h).chunk(3, -1)
        mask = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).tril()
        a = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).masked_fill(~mask, -torch.inf)
        h = h + self.proj(a.softmax(-1) @ v)
        h = self.norm(h + self.ff(h))
        return self.head(h), h


def corpus(seed, n):
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(0, 8, (n, 6), generator=g)
    return torch.stack((97+a, 105+a, 113+a, torch.full_like(a, 32)), -1).reshape(n, 24)


def forward_ce(model, x):
    z, h = model(x[:, :-1])
    return F.cross_entropy(z.flatten(0, 1), x[:, 1:].flatten()), h


def test_flag_off_exact():
    torch.manual_seed(1)
    a = TinyByteTransformer()
    b = copy.deepcopy(a)
    x = corpus(1, 8)
    ca, _ = forward_ce(a, x)
    cb, _ = forward_ce(b, x)
    loss = training_loss(cb, object(), object(), coeff=0.)
    assert loss is cb and torch.equal(ca, loss)
    ca.backward()
    loss.backward()
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.equal(p.grad, q.grad)
    for m in (a, b):
        torch.optim.SGD(m.parameters(), lr=.01).step()
    for p, q in zip(a.state_dict().values(), b.state_dict().values()):
        assert p.numpy().tobytes() == q.numpy().tobytes()
    assert torch.equal(a(x)[0], b(x)[0])


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('n', [0, 1, 2, 16])
def test_finite(dtype, n):
    h = torch.ones(n, 8, dtype=dtype, requires_grad=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        v, c = boundary_terms(h)
        loss = v+c
    assert v.dtype == c.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(h.grad).all()
    assert c.item() == 0.0
    assert v.item() == pytest.approx(.99 if n >= 2 else 0.)


def test_oracles():
    h = torch.tensor([[0., 0.], [2., 2.]], requires_grad=True)
    v, c = boundary_terms(h)
    assert v.item() == 0 and c.item() == 4
    c.backward()
    assert h.grad.abs().sum() > 0
    h = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    assert boundary_terms(h)[1].item() == 0
    assert effective_rank(h) == pytest.approx(2.)
    assert effective_rank(torch.ones(4, 2)) == 0


def test_mask_and_validation():
    torch.manual_seed(2)
    h = torch.randn(2, 4, 3, requires_grad=True)
    mask = torch.tensor([[True, False, True, False], [False, True, False, True]])
    ce = torch.tensor(2.)
    loss = training_loss(ce, h, mask, coeff=.2)
    v, c = boundary_terms(h[mask])
    assert torch.equal(loss, ce + .2*(v+c))
    loss.backward()
    assert torch.count_nonzero(h.grad[~mask]) == 0
    assert torch.count_nonzero(h.grad[mask]) > 0
    with pytest.raises(ValueError):
        training_loss(ce, h, mask.float(), coeff=1.)
    with pytest.raises(ValueError):
        training_loss(ce, h, mask, coeff=float('nan'))


def test_causality_and_state():
    torch.manual_seed(10)
    m = TinyByteTransformer()
    keys = tuple(m.state_dict())
    count = sum(p.numel() for p in m.parameters())
    x = corpus(2, 4)
    ce, h = forward_ce(m, x)
    training_loss(ce, h, x[:, :-1] == 32, coeff=.5).backward()
    assert tuple(m.state_dict()) == keys
    assert sum(p.numel() for p in m.parameters()) == count
    assert not list(m.buffers())
    m.eval()
    with torch.no_grad():
        z, h = m(x)
        for t in range(1, x.shape[1]):
            other = x.clone()
            other[:, t:] = (other[:, t:] + 17) % 256
            z2, h2 = m(other)
            assert torch.equal(z[:, :t], z2[:, :t])
            assert torch.equal(h[:, :t], h2[:, :t])
        assert training_loss(z, object(), coeff=1., training=False) is z


def test_five_seed_matched_toy_comparison():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rows = []
        for seed in (11, 22, 33, 44, 55):
            torch.manual_seed(seed)
            base = TinyByteTransformer()
            train = corpus(1000+seed, 256)
            held = corpus(2000+seed, 128)
            held = torch.stack([r for r in held if not (train == r).all(1).any()])
            order = torch.randint(0, len(train), (100, 16), generator=torch.Generator().manual_seed(3000+seed))
            pair = []
            for coeff in (0., .5):
                m = copy.deepcopy(base)
                opt = torch.optim.AdamW(m.parameters(), lr=.003)
                for idx in order:
                    opt.zero_grad(set_to_none=True)
                    x = train[idx]
                    ce, h = forward_ce(m, x)
                    loss = training_loss(ce, h, x[:, :-1] == 32, coeff=coeff, w_cov=.1)
                    assert torch.isfinite(loss)
                    loss.backward()
                    opt.step()
                m.eval()
                with torch.no_grad():
                    ce, h = forward_ce(m, held)
                    pair.append((ce.item()/math.log(2), effective_rank(h[held[:, :-1] == 32])))
            rows.append(pair)
            print(f'seed={seed} CE={pair[0]} DECORR={pair[1]}')
        r = torch.tensor(rows, dtype=torch.float64)
        print('mean [BPB, rank] CE/DECORR:', r.mean(0).tolist())
        assert torch.isfinite(r).all()
        assert (r[:, 1, 1] > r[:, 0, 1]).sum() >= 4
        assert r[:, 1, 1].mean() > r[:, 0, 1].mean()
    finally:
        torch.set_num_threads(old)
