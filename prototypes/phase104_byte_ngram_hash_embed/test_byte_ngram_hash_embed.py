import hashlib
import io
import math
import random

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from byte_ngram_hash_embed import ByteNGramHashEmbed


@pytest.mark.parametrize('packed', [False, True])
def test_causality_streaming_and_off(packed):
    torch.manual_seed(104)
    m = ByteNGramHashEmbed(19, 257)
    if packed:
        m = m.from_int8(m.export_int8())
    ids = torch.randint(0, 256, (3, 41))
    ids[:, :4] = torch.tensor([0, 255, 0, 128])
    base = torch.randn(3, 41, 19)
    full = m(ids, base)
    for cut in range(1, 42):
        assert torch.equal(m(ids[:, :cut], base[:, :cut]), full[:, :cut])
        changed = ids.clone()
        changed[:, cut:] ^= 255
        assert torch.equal(m(changed, base)[:, :cut], full[:, :cut])
    state = m.initial_state(3)
    out = []
    for t in range(ids.shape[1]):
        y, state = m.step(ids[:, t], base[:, t], state)
        out.append(y)
    assert torch.equal(torch.stack(out, dim=1), full)
    assert m(ids, base, enabled=False) is base
    y, s = m.step(ids[:, 0], base[:, 0], state, enabled=False)
    assert y.data_ptr() == base[:, 0].data_ptr() and s is state
    assert sum(t.numel() * t.element_size() for t in state) == 4 * 3
    assert m(ids[:, :0], base[:, :0]).shape == (3, 0, 19)


def test_reference_hash_and_padding():
    def ref(seq):
        h = 2166136261
        for p in seq:
            h = ((h ^ p) * 16777619) & 0xFFFFFFFF
        for _ in range(2):
            h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        return (h ^ (h >> 16)) % 4096
    x = list('é界🙂'.encode()) + [0, 255]
    m = ByteNGramHashEmbed(2)
    for n, row in zip((2, 3, 4), m.indices(torch.tensor([x]))):
        padded = [256] * (n-1) + x
        assert row.tolist() == [[ref(padded[t:t+n]) for t in range(len(x))]]


def test_zero_alpha_and_gradients():
    m = ByteNGramHashEmbed(7, 32, alpha=0)
    ids = torch.tensor([[1, 2, 3]])
    base = torch.ones(1, 3, 7, requires_grad=True)
    y = m(ids, base)
    assert torch.equal(y, base)
    y.sum().backward()
    assert torch.equal(base.grad, torch.ones_like(base))
    assert m.alpha.grad.abs() > 0
    assert torch.count_nonzero(m.weight.grad) == 0
    m.zero_grad()
    with torch.no_grad():
        m.alpha.fill_(1)
    m(ids, base).sum().backward()
    assert 0 < torch.count_nonzero(m.weight.grad) <= 3 * 3 * 7


def test_int8_roundtrip():
    m = ByteNGramHashEmbed(7, 31, alpha=0.37)
    with torch.no_grad():
        m.weight[0, 0].zero_()
    p = m.export_int8()
    f = io.BytesIO()
    torch.save(p, f)
    f.seek(0)
    restored = m.from_int8(torch.load(f, weights_only=True))
    p2 = restored.export_int8()
    for k in p:
        if isinstance(p[k], torch.Tensor):
            assert p[k].dtype == p2[k].dtype
            assert torch.equal(p[k].view(torch.uint8).reshape(-1) if p[k].ndim else p[k].reshape(1).view(torch.uint8),
                               p2[k].view(torch.uint8).reshape(-1) if p2[k].ndim else p2[k].reshape(1).view(torch.uint8))
        else:
            assert p[k] == p2[k]
    ids = torch.arange(256).reshape(1, -1)
    base = torch.randn(1, 256, 7)
    assert torch.equal(restored(ids, base), m.from_int8(p2)(ids, base))
    bad = dict(p, scales=torch.zeros_like(p['scales']))
    with pytest.raises(ValueError):
        m.from_int8(bad)


def test_no_matmul_or_kv():
    m = ByteNGramHashEmbed(8, 16)
    ids = torch.ones(2, dtype=torch.long)
    base = torch.ones(2, 8)
    state = m.initial_state(2)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
        m.step(ids, base, state)
    forbidden = {'aten::mm', 'aten::bmm', 'aten::matmul', 'aten::addmm', 'aten::linear', 'aten::einsum'}
    assert not forbidden.intersection(e.key for e in p.key_averages())
    assert set(state._fields) == {'history', 'count'}


# Fixed synthetic, non-benchmark smoke corpus. All arms receive identical bytes.
DOMAINS = {
    'prose': ('The {a} bird crossed the {b} valley. ', 'Near the {b} lake, a {a} moth rested. '),
    'code': ('def {a}_{b}(x): return x.strip()\n', 'let {a}_{b} = value.trim();\n'),
    'instruction': ('Please sort the {a} files by {b} name. ', 'Describe the {b} route in {a} words. '),
    'unicode': ('Café {a} — 東京 {b} 🙂. ', 'Été {b}, mañana {a}, 世界! '),
    'math': ('{a} + {b} = sum; ', '{a} - {b} = difference; '),
}


def corpus(split):
    rng = random.Random(104 if split == 'train' else 105)
    count = 48 if split == 'train' else 16
    words = ('red', 'oak', 'blue', 'north') if split == 'train' else ('gold', 'elm', 'green', 'south')
    return {d: [(rng.choice(forms).format(a=rng.choice(words), b=rng.choice(words))).encode('utf-8')
                for _ in range(count if d != 'math' else count // 4)] for d, forms in DOMAINS.items()}


def digest(data):
    return hashlib.sha256(b''.join(b'\x00' + d.encode() + b'\x00' + r
                                   for d, rows in data.items() for r in rows)).hexdigest()


def batch(rows):
    t = max(map(len, rows)) - 1
    x = torch.zeros(len(rows), t, dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, r in enumerate(rows):
        x[i, :len(r)-1] = torch.tensor(list(r[:-1]))
        y[i, :len(r)-1] = torch.tensor(list(r[1:]))
    return x, y


class TinyLM(nn.Module):
    def __init__(self, candidate):
        super().__init__()
        self.byte = nn.Embedding(256, 24)
        self.head = nn.Linear(48, 256)
        self.ngram = ByteNGramHashEmbed(24, 256, alpha=1) if candidate else None

    def forward(self, ids):
        e = self.byte(ids)
        if self.ngram is not None:
            e = self.ngram(ids, e)
        else:
            # Match forward residual elementwise arithmetic, not table reads,
            # parameter count, optimizer work or end-to-end FLOPs.
            z = torch.zeros_like(e)
            e = e + ((z + z) + z) * 1.0
        denom = torch.arange(1, e.shape[1]+1, dtype=e.dtype)[None, :, None]
        return self.head(torch.cat((e, e.cumsum(1) / denom), dim=-1))


def loss(model, x, y, reduction='mean'):
    return F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1), reduction=reduction)


def test_five_seed_bpb_smoke():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train, held = corpus('train'), corpus('held')
        tr = [r for rows in train.values() for r in rows]
        math_share = sum(map(len, train['math'])) / sum(map(len, tr))
        assert math_share <= 0.15
        print(f'CORPUS train={digest(train)} held={digest(held)} math_share={math_share:.6f}')
        print('seed,domain,plain_bpb,hash_bpb,delta')
        held_batches = {d: batch(rows) for d, rows in held.items()}
        for seed in (104, 105, 106, 107, 108):
            scores = []
            for candidate in (False, True):
                torch.manual_seed(seed)
                m = TinyLM(candidate)
                opt = torch.optim.AdamW(m.parameters(), lr=0.015)
                rng = random.Random(seed)
                for _ in range(50):
                    x, y = batch(rng.sample(tr, 16))
                    opt.zero_grad()
                    loss(m, x, y).backward()
                    opt.step()
                with torch.no_grad():
                    scores.append({d: float(loss(m, x, y, 'sum') / (y.ne(-100).sum() * math.log(2)))
                                   for d, (x, y) in held_batches.items()})
            for d in held:
                a, b = scores[0][d], scores[1][d]
                assert math.isfinite(a) and math.isfinite(b)
                print(f'{seed},{d},{a:.6f},{b:.6f},{b-a:+.6f}')
        # Deliberately no gain assertion: a negative result is valid smoke evidence.
    finally:
        torch.set_num_threads(old)
