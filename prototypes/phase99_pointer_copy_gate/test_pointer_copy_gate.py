"""CPU standalone contracts; toy aligned copy experiment is not model science."""
import io
import random
import string
import uuid

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from pointer_copy_gate import BASE_PARAMETERS, PointerCopyGate, copy_distribution


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def inputs():
    g = torch.Generator().manual_seed(99)
    ids = torch.randint(0, 256, (2, 13), generator=g)
    ids[:, 2:5] = 17
    return (torch.randn(2, 13, 256, generator=g),
            torch.randn(2, 13, 19, generator=g),
            torch.rand(2, 13, 13, generator=g), ids)


def test_scatter_duplicates_and_mask():
    ids = torch.tensor([[65, 65, 255, 0]])
    a = torch.tensor([[[1., 2., 3., 1000.]]])
    p = copy_distribution(a, ids, 2)
    assert p[0, 0, 65] == .5 and p[0, 0, 255] == .5
    assert p[0, 0, 0] == 0 and p.sum() == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_simplex_and_gradients(dtype):
    lm, h, a, ids = inputs()
    lm, h, a = [x.to(dtype).requires_grad_() for x in (lm, h, a)]
    model = PointerCopyGate(h.shape[-1])
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        lp = model(lm, h, a, ids, enabled=True)
    assert lp.dtype == torch.float32
    torch.testing.assert_close(lp.exp().sum(-1), torch.ones_like(lp[..., 0]), atol=1e-6, rtol=0)
    (-lp[..., 17].mean()).backward()
    for x in (lm.grad, h.grad, a.grad, model.gate.weight.grad, model.gate.bias.grad):
        assert x is not None and torch.isfinite(x).all()
    assert model.gate.weight.grad.abs().sum() > 0


def test_flag_off_bit_parity_and_zero_cache():
    lm, h, a, ids = inputs()
    model = PointerCopyGate(h.shape[-1])
    before = set(model.state_dict())
    # Invalid optional arguments must not even be touched while disabled.
    out = model(lm, object(), object(), object())
    assert out is lm and torch.equal(out.view(torch.int32), lm.view(torch.int32))
    model(lm, h, a, ids, enabled=True)
    assert set(model.state_dict()) == before == {"gate.weight", "gate.bias"}
    assert not list(model.buffers()) and model.added_kv_bytes == 0
    assert sum(p.numel() for p in model.parameters()) == h.shape[-1] + 1
    assert sum(p.numel() for p in model.parameters()) / BASE_PARAMETERS <= .001


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefix_and_streaming(dtype):
    lm, h, a, ids = inputs()
    lm, h, a = [x.to(dtype) for x in (lm, h, a)]
    model = PointerCopyGate(h.shape[-1])
    with torch.no_grad():
        model.gate.weight.copy_(torch.linspace(-.2, .2, h.shape[-1])[None])
        full = model(lm, h, a, ids, enabled=True)
        for t in range(1, ids.shape[1] + 1):
            short = model(lm[:, :t], h[:, :t], a[:, :t, :t], ids[:, :t], enabled=True)
            assert torch.equal(full[:, :t], short), f"prefix discrepancy at {t}"
            step = model(lm[:, t-1:t], h[:, t-1:t], a[:, t-1:t, :t], ids[:, :t], enabled=True, query_start=t-1)
            torch.testing.assert_close(step, full[:, t-1:t], atol=1e-5, rtol=0)
        changed = ids.clone(); changed[:, 6:] = 255 - changed[:, 6:]
        dirty = a.clone(); dirty[:, :6, 6:] = float("nan")
        alt = model(lm, h, dirty.masked_fill(torch.arange(13)[None, :, None] >= 6, 0), changed, enabled=True)
        assert torch.equal(full[:, :6], alt[:, :6])


def test_empty_mass_and_extreme_gate():
    lm, h, a, ids = inputs()
    model = PointerCopyGate(h.shape[-1])
    out = model(lm, h, torch.zeros_like(a), ids, enabled=True)
    assert torch.equal(out, F.log_softmax(lm, -1))
    with torch.no_grad():
        model.gate.bias.fill_(1000)
    out = model(lm, h, a, ids, enabled=True)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.exp().sum(-1), torch.ones_like(out[..., 0]), atol=1e-6, rtol=0)


@pytest.mark.parametrize("bad", ["id", "negative", "nan", "offset"])
def test_invalid_inputs(bad):
    _, _, a, ids = inputs()
    if bad == "id": ids[0, 0] = 256
    if bad == "negative": a[0, 0, 0] = -1
    if bad == "nan": a[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        copy_distribution(a, ids, 1 if bad == "offset" else 0)


@pytest.mark.parametrize("seed", range(5))
def test_int8_roundtrip(seed):
    g = torch.Generator().manual_seed(seed)
    lm, h, a, ids = inputs()
    model = PointerCopyGate(h.shape[-1])
    with torch.no_grad():
        model.gate.weight.copy_(torch.randn(1, h.shape[-1], generator=g) if seed else torch.zeros(1, h.shape[-1]))
    packed = model.pack_int8()
    buf = io.BytesIO(); torch.save(packed, buf); buf.seek(0)
    loaded = torch.load(buf, weights_only=True)
    restored = PointerCopyGate.from_int8(loaded)
    repacked = restored.pack_int8()
    for name in packed:
        assert packed[name].dtype == repacked[name].dtype
        assert torch.equal(packed[name], loaded[name])
        assert torch.equal(packed[name], repacked[name])
        assert packed[name].reshape(-1).view(torch.uint8).tolist() == repacked[name].reshape(-1).view(torch.uint8).tolist()
    again = PointerCopyGate.from_int8(repacked)
    assert torch.equal(restored(lm, h, a, ids, enabled=True), again(lm, h, a, ids, enabled=True))


KINDS = ("hex", "uuid", "camelCase", "numbers")


def samples(rng, kind, n, excluded=()):
    seen = set(excluded); result = []
    while len(result) < n:
        if kind == "hex": s = ''.join(rng.choices('0123456789abcdef', k=16))
        elif kind == "uuid": s = str(uuid.UUID(int=rng.getrandbits(128), version=4))
        elif kind == "camelCase": s = ''.join(rng.choices(string.ascii_lowercase, k=8)) + rng.choice(string.ascii_uppercase) + ''.join(rng.choices(string.ascii_lowercase, k=7))
        else: s = ''.join(rng.choices(string.digits, k=16))
        if s not in seen:
            seen.add(s); result.append(s)
    return torch.tensor([list(s.encode('utf-8')) for s in result]), seen


def prompt(source):
    return torch.cat((source, torch.full((len(source), 1), ord('|'), dtype=torch.long)), 1)


def aligned(ids, query_start, steps, origin, embedding):
    # Known positional alignment shared by both arms, not learned attention.
    index = torch.arange(query_start, query_start + steps) - origin
    a = torch.zeros(len(ids), steps, ids.shape[1])
    a.scatter_(-1, index[None, :, None].expand(len(ids), -1, 1), 1.)
    h = a @ embedding[ids]
    return h, a


def rollout(head, gate, source, embedding, enabled):
    ids = prompt(source); origin = ids.shape[1] - 1
    for _ in range(source.shape[1]):
        t = ids.shape[1] - 1
        h, a = aligned(ids, t, 1, origin, embedding)
        lp = gate(head(h), h, a, ids, enabled=enabled, query_start=t)
        ids = torch.cat((ids, lp.argmax(-1)), 1)
    return ids[:, origin+1:]


@pytest.mark.parametrize("seed", range(5))
def test_synthetic_verbatim_copy(seed):
    # Matched initialization, data, context, optimizer, updates and seed.
    # The baseline learns a standard 256-way linear LM readout over the
    # same aligned context features; it is deliberately a small toy LM.
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        rng = random.Random(seed)
        embedding = torch.randn(256, 12)
        base = nn.Linear(12, 256); candidate = nn.Linear(12, 256)
        candidate.load_state_dict(base.state_dict())
        gate = PointerCopyGate(12)
        opt_a = torch.optim.Adam(base.parameters(), lr=.03)
        opt_b = torch.optim.Adam([*candidate.parameters(), *gate.parameters()], lr=.03)
        data = []
        for kind in KINDS:
            train, seen = samples(rng, kind, 24)
            test, _ = samples(rng, kind, 16, seen)
            data.append((kind, train, test))
        for _ in range(4):
            for _, train, _ in data:
                ids = torch.cat((prompt(train), train[:, :-1]), 1)
                origin = train.shape[1]
                h, a = aligned(ids, origin, origin, origin, embedding)
                opt_a.zero_grad(); opt_b.zero_grad()
                la = F.cross_entropy(base(h).flatten(0, 1), train.flatten())
                lb = F.nll_loss(gate(candidate(h), h, a, ids, enabled=True, query_start=origin).flatten(0, 1), train.flatten())
                la.backward(); lb.backward(); opt_a.step(); opt_b.step()
        with torch.no_grad():
            failures = []
            for kind, _, test in data:
                a = rollout(base, gate, test, embedding, False)
                b = rollout(candidate, gate, test, embedding, True)
                exact_a = (a == test).all(-1).float().mean().item()
                exact_b = (b == test).all(-1).float().mean().item()
                print(f"seed={seed} kind={kind} exact_lm={exact_a:.3f} exact_pointer={exact_b:.3f} byte_lm={(a==test).float().mean():.3f} byte_pointer={(b==test).float().mean():.3f}")
                if not (exact_b >= .90 and exact_b - exact_a >= .20):
                    failures.append((kind, exact_a, exact_b))
            assert not failures, f"unchanged per-domain gain gate failed: {failures}"
