import copy
import io
import math
import time

import pytest
import torch
from torch import nn

from algebraic_rls_solver import StreamingRidge, pack_int8, unpack_int8


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def problem(seed):
    gen = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)
    layer = nn.Linear(12, 5, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(rand(5, 12) / 4)
        layer.bias.copy_(rand(5) / 4)
    w0 = layer.weight.detach().T.clone()
    target = w0 + rand(12, 5) / 3
    h, a, test, anchor_test = rand(96, 12), rand(48, 12), rand(64, 12), rand(64, 12)
    # Protected directions are deliberately disjoint from most domain shift.
    a[:, 6:] *= 0.1
    anchor_test[:, 6:] *= 0.1
    y = h @ target + layer.bias.detach() + 0.01 * rand(96, 5)
    return layer, h, y, a, test, test @ target + layer.bias.detach(), anchor_test


def collect(layer, h, y, a):
    s = StreamingRidge(layer)
    for x, t in zip(h.split(17), y.split(17)):
        s.update(x, t)
    for x in a.split(13):
        s.update_anchor(x)
    return s


def test_optimum_and_no_backward(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("autograd invoked by algebraic path")
    monkeypatch.setattr(torch.Tensor, "backward", forbidden)
    monkeypatch.setattr(torch.autograd, "backward", forbidden)
    monkeypatch.setattr(torch.autograd, "grad", forbidden)
    layer, h, y, a, *_ = problem(11)
    s = collect(layer, h.requires_grad_(), y.requires_grad_(), a)
    reg, anchor = 0.3, 2.0
    w = s.solve(lambda_reg=reg, lambda_anchor=anchor)
    x = torch.cat([h.detach(), math.sqrt(anchor)*a, math.sqrt(reg)*torch.eye(12, dtype=h.dtype)])
    t = torch.cat([y.detach()-s.bias, math.sqrt(anchor)*a@s.w0, torch.zeros(12, 5, dtype=h.dtype)])
    expected = torch.linalg.lstsq(x, t, driver="gelsd").solution
    assert (w-expected).abs().max() <= 1e-6
    assert (s.g@w+anchor*s.a@(w-s.w0)+reg*w-s.b).abs().max() <= 1e-6
    assert not w.requires_grad and s.rows == 96 and s.anchor_rows == 48
    s.apply(w)
    assert all(p.grad is None for p in layer.parameters())


def test_anchor_and_streaming():
    layer, h, y, a, *_ = problem(22)
    s = collect(layer, h, y, a)
    full = StreamingRidge(layer)
    full.update(h, y)
    full.update_anchor(a)
    assert torch.allclose(s.solve(), full.solve(), atol=1e-12, rtol=0)
    weak = s.solve(lambda_anchor=0)
    strong = s.solve(lambda_anchor=100)
    assert (a@(strong-s.w0)).square().mean() < (a@(weak-s.w0)).square().mean()/10


def test_existing_byte_readout_and_codec():
    gen = torch.Generator().manual_seed(33)
    layer = nn.Linear(8, 256, dtype=torch.float64)
    ids = torch.randint(0, 256, (2, 12), generator=gen)
    table = torch.randn(256, 8, generator=gen, dtype=torch.float64)
    # Frozen causal feature fixture; no attention, no donors, no cache.
    h = table[ids].cumsum(1)
    params = [(id(p), p.numel()) for p in layer.parameters()]
    keys = list(layer.state_dict())
    s = StreamingRidge(layer)
    with torch.no_grad():
        s.update(h[:, :-1], torch.nn.functional.one_hot(ids[:, 1:], 256).double())
        s.update_anchor(h[:, :3])
        s.apply(s.solve())
        for i in range(1, ids.shape[1]+1):
            # Same per-position matvec kernel to test exact causality, not GEMM shape effects.
            read = lambda z: torch.stack([layer(z[:, j]) for j in range(z.shape[1])], 1)
            assert torch.equal(read(table[ids[:, :i]].cumsum(1)), read(h)[:, :i])
    assert [(id(p), p.numel()) for p in layer.parameters()] == params
    assert list(layer.state_dict()) == keys and not list(layer.buffers())
    packed = pack_int8(layer.weight)
    buf = io.BytesIO()
    torch.save(packed, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=True)
    assert all(torch.equal(a, b) for a, b in zip(packed, loaded))
    assert torch.equal(unpack_int8(packed), unpack_int8(loaded))
    assert all(torch.equal(a, b) for a, b in zip(packed, pack_int8(unpack_int8(loaded))))


def test_fail_closed():
    layer, h, y, a, *_ = problem(44)
    s = StreamingRidge(layer)
    with pytest.raises(ValueError):
        s.solve()
    with pytest.raises(ValueError):
        s.update(h, y[:-1])
    with pytest.raises(ValueError):
        s.update(h*float("nan"), y)
    s.update(h, y)
    with pytest.raises(ValueError):
        s.solve()
    s.update_anchor(a)
    with pytest.raises(ValueError):
        s.solve(lambda_reg=0)
    with torch.no_grad():
        layer.weight.add_(1)
    with pytest.raises(RuntimeError):
        s.apply(s.solve())


@pytest.mark.parametrize("seed", [11, 22, 33, 44, 55])
def test_cpu_comparison(seed):
    layer, h, y, a, test, target, held_anchor = problem(seed)
    other = copy.deepcopy(layer)
    other.bias.requires_grad_(False)
    w0 = layer.weight.detach().T.clone()
    reg, anchor = 0.3, 2.0
    # Warm optimizer machinery outside timing; actual optimizer allocation is timed.
    torch.optim.AdamW([nn.Parameter(torch.zeros(1))], lr=0.03)
    start = time.perf_counter()
    s = collect(layer, h, y, a)
    s.apply(s.solve(lambda_reg=reg, lambda_anchor=anchor))
    ridge_s = time.perf_counter()-start
    start = time.perf_counter()
    opt = torch.optim.AdamW([other.weight], lr=0.03, weight_decay=0)
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        w = other.weight.T
        loss = ((other(h)-y).square().sum()+anchor*(a@(w-w0)).square().sum()+reg*w.square().sum())/h.numel()
        loss.backward()
        opt.step()
    adam_s = time.perf_counter()-start
    with torch.no_grad():
        def metrics(m):
            w = m.weight.T
            return ((m(test)-target).square().mean().item(),
                    (held_anchor@(w-w0)).square().mean().item(),
                    ((m(h)-y).square().sum()+anchor*(a@(w-w0)).square().sum()+reg*w.square().sum()).item())
        r, b = metrics(layer), metrics(other)
    assert all(math.isfinite(x) for x in (*r, *b, ridge_s, adam_s))
    assert r[2] <= b[2]+1e-9  # objective optimum, not a held-out quality claim
    print(f"seed={seed} ridge_s={ridge_s:.6f} adam_s={adam_s:.6f} ridge_mse={r[0]:.8f} adam_mse={b[0]:.8f} ridge_anchor={r[1]:.8f} adam_anchor={b[1]:.8f} ridge_obj={r[2]:.8f} adam_obj={b[2]:.8f}")
