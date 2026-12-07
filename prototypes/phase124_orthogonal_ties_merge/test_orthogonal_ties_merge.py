import copy
import io
import math
import json
import hashlib
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from orthogonal_ties_merge import merge, trim, anchor_null, pack_int8, unpack_int8

# Authored synthetic byte sequences; no external data or donor execution.
TRAIN = [
    'The harbor sleeps under silver clouds. A gentle breeze carries the scent of rain. The birds return to the quiet shore.',
    'def render(items):\n    output = []\n    for item in items:\n        output.append(str(item))\n    return output\n',
    'Please sort the names alphabetically. Return only the requested list. Keep the original spelling and omit the heading.',
]
EVAL = [
    'The evening sky glows above the meadow. A soft wind moves through the trees and the river flows onward.',
    'def collect(values):\n    result = []\n    for value in values:\n        result.append(repr(value))\n    return result\n',
    'Arrange the words in reverse order. Preserve capitalization and provide the answer without additional commentary.',
]
BASE = 'A quiet room holds a wooden table. The open window lets in the morning light. Read the note and close the door.'
CAL = 'a calm sea and a small boat at the coast. the sun is low.'
ANCHOR = 'A small village rests beside a lake. The sky is pale and the evening air is cool.'
SEEDS = (11, 22, 33, 44, 55)
NAMES = ('prose', 'code', 'instruction', 'anchor_proxy')


class ByteModel(nn.Module):
    """Causal bigram MLP; same inference graph for every arm, no KV cache."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, 48)
        self.hidden = nn.Linear(48, 48)
        self.head = nn.Linear(48, 256, bias=False)

    def features(self, x):
        return self.hidden(self.embedding(x)).tanh()

    def forward(self, x):
        # Fixed per-position operation shape: exact prefix comparison.
        return torch.stack([self.head(self.features(x[:, i])) for i in range(x.shape[1])], dim=1)


def pairs(doc):
    x = torch.tensor(list(doc.encode('utf-8')), dtype=torch.long)
    return x[:-1], x[1:]


def train(model, docs, steps):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.02)
    for i in range(steps):
        x, y = pairs(docs[i % len(docs)])
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model.head(model.features(x)), y).backward()
        opt.step()
    return model


@torch.no_grad()
def score(model):
    result = {}
    for name, doc in zip(NAMES, EVAL + [ANCHOR]):
        x, y = pairs(doc)
        result[name] = F.cross_entropy(model.head(model.features(x)), y).item() / math.log(2)
    return result


def trial(seed):
    torch.manual_seed(seed)
    base = train(ByteModel(), [BASE], 80)
    for p in base.parameters():
        p.requires_grad_(False)
    base.head.weight.requires_grad_(True)
    specialists = [train(copy.deepcopy(base), [doc], 60) for doc in TRAIN]
    joint = train(copy.deepcopy(base), TRAIN, 180)
    with torch.no_grad():
        h = base.features(pairs(CAL)[0]).double()
        cov = h.T @ h / len(h)
    states = [s.state_dict() for s in specialists]
    models = {'base': base, 'joint': joint}
    for name, opts in [('naive', {'naive': True}), ('ties', {}), ('protected', {'anchors': {'head.weight': cov}})]:
        m = copy.deepcopy(base)
        m.load_state_dict(merge(base.state_dict(), states, **opts))
        models[name] = m
    for m in models.values():
        assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in base.parameters())
        assert list(m.state_dict()) == list(base.state_dict())
    scores = {name: score(m) for name, m in models.items()}
    scores['specialists'] = {name: score(m)[name] for name, m in zip(NAMES, specialists)}
    return scores


def gate(rows):
    # Frozen: every seed, every domain <= both controls; strict mean gain >= .01
    # over joint and naive; anchor <= base + .01. TIES also reported separately.
    return all(all(r['protected'][d] <= min(r['joint'][d], r['naive'][d]) for d in NAMES[:3])
               and r['protected']['anchor_proxy'] - r['base']['anchor_proxy'] <= .01
               for r in rows) and all(
        sum(r[c][d] - r['protected'][d] for r in rows for d in NAMES[:3]) / (3 * len(rows)) >= .01
        for c in ('joint', 'naive'))


def test_trim_sign_and_weighting():
    assert torch.equal(trim(torch.tensor([2., -2., 1., 0.]), .25), torch.tensor([2., 0., 0., 0.]))
    b = {'w': torch.zeros(4)}
    s = [{'w': torch.tensor([2., 2., 4., 0.])}, {'w': torch.tensor([-2., -1., 2., 3.])}]
    assert torch.equal(merge(b, s, keep=1)['w'], torch.tensor([0., 2., 3., 3.]))
    assert torch.equal(merge(b, s, keep=1, weights=[1, 2])['w'], torch.tensor([-2., 0., 8/3, 3.]))
    assert torch.equal(merge(b, s, naive=True)['w'], torch.tensor([0., .5, 3., 1.5]))
    assert torch.equal(merge(b, s, alpha=0)['w'], b['w'])
    with pytest.raises(ValueError):
        merge(b, s, weights=[0, 0])
    with pytest.raises(ValueError):
        merge(b, [{'w': torch.zeros(5)}])


def test_projection_and_controls():
    h = torch.tensor([[1., 2., 0.], [2., 4., 0.]], dtype=torch.float64)
    c = h.T @ h
    d = torch.tensor([[1., 2., 3.]], dtype=torch.float64)
    p = anchor_null(d, c)
    assert torch.allclose(h @ p.T, torch.zeros(2, 1, dtype=h.dtype), atol=1e-12)
    assert torch.allclose(p, torch.tensor([[0., 0., 3.]], dtype=h.dtype), atol=1e-12)
    assert torch.equal(anchor_null(d, torch.zeros(3, 3)), d)
    assert torch.equal(anchor_null(d, torch.eye(3)), torch.zeros_like(d))
    assert (h @ d.T).abs().max() > 0
    with pytest.raises(ValueError):
        anchor_null(d, -torch.eye(3))


def test_identity_causality_codec_and_shape():
    torch.manual_seed(7)
    model = ByteModel().eval()
    base = copy.deepcopy(model.state_dict())
    specialist = {k: v + .01 for k, v in base.items()}
    unchanged = merge(base, [specialist], alpha=0)
    assert all(torch.equal(base[k].view(torch.int32), unchanged[k].view(torch.int32)) for k in base)
    model.load_state_dict(merge(base, [specialist]))
    assert len(list(model.buffers())) == 0  # no persistent KV state in this graph
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in base.values())
    with torch.no_grad():
        for i in range(100):
            x = torch.randint(256, (2, 8))
            n = i % 7 + 1
            y = x.clone()
            y[:, n:] = (y[:, n:] + 1) % 256
            assert torch.equal(model(x)[:, :n], model(y)[:, :n])
            assert torch.equal(model(x)[:, :n], model(x[:, :n]))
    packed = pack_int8(model.state_dict())
    stream = io.BytesIO()
    torch.save(packed, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    decoded = unpack_int8(restored)
    for k, (q, s) in packed.items():
        rq, rs = restored[k]
        assert torch.equal(q, rq) and torch.equal(s.view(torch.int64), rs.view(torch.int64))
        assert torch.equal((decoded[k] / rs).round().to(torch.int8), q)
    model.load_state_dict(decoded)
    assert torch.isfinite(model(torch.tensor([[0, 255]]))).all()


def test_split_firewall():
    docs = TRAIN + EVAL + [BASE, CAL, ANCHOR]
    windows = [{b[i:i+32] for i in range(len(b)-31)} for b in map(lambda s: s.encode('utf-8'), docs)]
    assert all(windows)
    assert all(not a & b for i, a in enumerate(windows) for b in windows[i+1:])


def test_five_seed_experiment():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = [trial(s) for s in SEEDS]
    assert all(math.isfinite(v) for r in rows for arm in r.values() for v in arm.values())
    # Reporting a negative science result is not a pytest failure.
    print(json.dumps({'seeds': SEEDS, 'rows': rows, 'proxy_gate': gate(rows),
                      'math_share': 0., 'donor_forward_calls': 0,
                      'corpus_sha256': hashlib.sha256(json.dumps([TRAIN, EVAL, BASE, CAL, ANCHOR]).encode()).hexdigest()}, indent=2))
