import io
import json
import math
import time

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from qk_norm_softcap import (QKNormSoftCap, _rope, standard_attention,
                             added_parameters, cache_bytes, pack_int8, unpack_int8)


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("norm,cap", [(False, 0.), (True, 0.), (False, 50.), (True, 50.)])
def test_prefix_stream_cache(dtype, norm, cap):
    m = QKNormSoftCap(2, 8, norm, cap)
    max_error = 0.
    for seed in range(100):
        g = torch.Generator().manual_seed(seed)
        q, k, v = [torch.randn(1, 2, 7, 8, generator=g).to(dtype) for _ in range(3)]
        full, cache, peak = m(q, k, v)
        n = 1 + seed % 6
        prefix = m(q[..., :n, :], k[..., :n, :], v[..., :n, :])[0]
        assert torch.equal(full[..., :n, :], prefix)
        c, chunks = None, []
        for a, b in [(0, 2), (2, 3), (3, 7)]:
            y, c, _ = m(q[..., a:b, :], k[..., a:b, :], v[..., a:b, :], c)
            chunks.append(y)
        max_error = max(max_error, (torch.cat(chunks, -2).float() - full.float()).abs().max().item())
        assert cache_bytes(c) == cache_bytes(cache) == 2 * k.numel() * k.element_size()
        assert all(torch.equal(a, b) for a, b in zip(c, cache))
        if cap:
            assert peak <= cap
    assert max_error <= 1e-5


def test_flag_off_and_budget():
    torch.manual_seed(2)
    q, k, v = [torch.randn(2, 3, 5, 8) for _ in range(3)]
    m = QKNormSoftCap(3, 8)
    expected, _ = standard_attention(_rope(q, 0), _rope(k, 0), v)
    actual, _, _ = m(q, k, v)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert sum(p.numel() for p in m.parameters()) == 0
    assert sum(p.numel() for p in QKNormSoftCap(3, 8, True, 50).parameters()) == 48
    assert added_parameters(12, 64, 16) == 24576 > 122100000 * .0002
    assert added_parameters(8, 64, 16) <= 122100000 * .0002


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cap_and_autocast(dtype):
    q = torch.full((1, 2, 4, 8), 10000., dtype=dtype, requires_grad=True)
    k = q.detach().clone().requires_grad_()
    v = torch.randn_like(q)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        raw = QKNormSoftCap(2, 8)(q, k, v)[2]
        y, _, peak = QKNormSoftCap(2, 8, False, 50)(q, k, v)
        z, _, norm_peak = QKNormSoftCap(2, 8, True, 50)(q, k, v)
    assert raw > 50 and peak == 50 and norm_peak <= 50
    (y.float().square().mean() + z.float().square().mean()).backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all()


def test_int8_serialization():
    m = QKNormSoftCap(2, 8, True, 50)
    with torch.no_grad():
        m.q_scale.copy_(torch.linspace(.4, 1.6, 16).reshape(2, 8))
    packed = {name: pack_int8(p) for name, p in m.state_dict().items()}
    buf = io.BytesIO()
    torch.save(packed, buf)
    buf.seek(0)
    restored = torch.load(buf, weights_only=True)
    a, b = QKNormSoftCap(2, 8, True, 50), QKNormSoftCap(2, 8, True, 50)
    for name, (q, s) in packed.items():
        rq, rs = restored[name]
        assert torch.equal(q, rq) and torch.equal(s.view(torch.int32), rs.view(torch.int32))
        assert torch.equal(pack_int8(unpack_int8(rq, rs))[0], q)
    a.load_state_dict({n: unpack_int8(*p) for n, p in packed.items()})
    b.load_state_dict({n: unpack_int8(*p) for n, p in restored.items()})
    x = torch.randn(1, 2, 5, 8)
    assert torch.equal(a(x, x, x)[0], b(x, x, x)[0])


TRAIN = [b"Rain feeds rivers.", b"def add(a,b): return a+b", b"Sort red then blue.",
         b"if ready: open gate", b"name=oak;kind=tree", b"2+3=5"]
EVAL = [b"Wind moves clouds.", b"def sub(x,y): return x-y", b"List blue then red.",
        b"if cold: close door", b"name=elm;kind=tree", b"3+4=7"]
DOMAINS = ["prose", "code", "instruction", "logic", "structured", "math"]


class TinyByteModel(nn.Module):
    def __init__(self, active):
        super().__init__()
        self.embed = nn.Embedding(256, 24)
        self.qkv = nn.Linear(24, 72)
        self.attn = QKNormSoftCap(3, 8, active, 50. if active else 0.)
        self.head = nn.Linear(24, 256)

    def forward(self, x):
        h = self.embed(x)
        q, k, v = self.qkv(h).reshape(x.shape[0], x.shape[1], 3, 3, 8).permute(2, 0, 3, 1, 4)
        y = self.attn(q, k, v)[0].transpose(1, 2).reshape_as(h)
        return self.head(h + y)


def loss_on(model, text):
    ids = torch.tensor(list(text), dtype=torch.long)[None, :]
    return F.cross_entropy(model(ids[:, :-1]).float().flatten(0, 1), ids[:, 1:].flatten())


def diagnostic(seed, lr, active, bf16):
    torch.manual_seed(seed)
    model = TinyByteModel(active)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses, grads = [], []
    start = time.perf_counter()
    for i in range(36):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            loss = loss_on(model, TRAIN[i % len(TRAIN)])
        loss.backward()
        grad = torch.stack([p.grad.detach().float().norm() for p in model.parameters()]).norm()
        losses.append(loss.item())
        grads.append(grad.item())
        if not math.isfinite(losses[-1]) or not math.isfinite(grads[-1]):
            break
        opt.step()
    seconds = time.perf_counter() - start
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        bpb = [loss_on(model, t).item() / math.log(2) for t in EVAL]
    def spikes(xs):
        # Fixed threshold, denominator includes all attempted steps.
        return sum(not math.isfinite(x) or x > 2 * max(xs[0], 1e-12) for x in xs) / len(xs)
    return dict(seed=seed, lr=lr, precision="bf16" if bf16 else "fp32", arm="qk_cap" if active else "standard", bpb=bpb,
                loss_spikes=spikes(losses), grad_spikes=spikes(grads), steps=len(losses),
                seconds=seconds, finite=all(map(math.isfinite, losses + grads + bpb)))


@pytest.mark.parametrize("bf16", [False, True])
def test_five_seed_cpu_comparison(bf16):
    assert len(TRAIN[-1]) / sum(map(len, TRAIN)) <= .15
    assert not set(TRAIN) & set(EVAL)
    # Shared initial parameters are exactly matched; added scales start at one.
    torch.manual_seed(0)
    a = TinyByteModel(False).state_dict()
    torch.manual_seed(0)
    b = TinyByteModel(True).state_dict()
    assert all(torch.equal(v, b[k]) for k, v in a.items())
    rows = [diagnostic(s, lr, active, bf16) for s in range(5) for lr in (.003, .1) for active in (False, True)]
    print("PHASE131_DIAGNOSTIC=" + json.dumps(rows, allow_nan=True))
    assert len(rows) == 20 and all(len(r["bpb"]) == 6 for r in rows)
    assert all(r["finite"] and r["steps"] == 36 for r in rows if r["arm"] == "qk_cap")
    # No assertion of relative scientific superiority: report negative results too.
