import copy
import io
import math
import time
from unittest.mock import patch

import pytest
import torch
from hybrid_mezo_ridge import ByteMLP, Hybrid, Ridge, bpb, pass_rate, mezo, pack_int8, unpack_int8


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def data(seed):
    # Independent ASCII codebook domains; no repeated context within each split.
    g = torch.Generator().manual_seed(seed)
    def domain(offset, codes):
        rows = torch.tensor([[offset+i, 97+j, codes[(i ^ j) % 4]]
                             for i in range(8) for j in range(8)])
        return rows[torch.randperm(len(rows), generator=g)]
    a = domain(65, b'qrst')
    d = domain(73, b'wxyz')
    return a[:40], a[40:52], a[52:], d[:48], d[48:]


def warm(seed, anchor):
    torch.manual_seed(seed)
    m = ByteMLP()
    opt = torch.optim.AdamW(m.parameters(), lr=.02)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        bpb(m, anchor).backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    m.embedding.weight.requires_grad_(False)
    return m.eval()


def test_zero_backward_inference_and_causality():
    torch.manual_seed(8)
    a, guard, _, d, _ = data(8)
    m = ByteMLP().eval()
    before = [(n, id(p), p.numel()) for n, p in m.named_parameters()]
    buffers = list(m.named_buffers())
    h = Hybrid(m, a, guard, k=1)
    def forbidden(*args, **kwargs):
        raise AssertionError('backward forbidden')
    with patch.object(torch.Tensor, 'backward', forbidden), patch.object(torch.autograd, 'backward', forbidden), patch.object(torch.autograd, 'grad', forbidden):
        for mode in ('hybrid', 'mezo', 'ridge'):
            h.step(d, 13, mode=mode)
        h.step(d, 14, discrete=True)
    assert h.solves == 3 and h.donor_forward_calls == 0
    assert all(p.grad is None for p in m.parameters())
    assert before == [(n, id(p), p.numel()) for n, p in m.named_parameters()]
    assert buffers == list(m.named_buffers()) == []
    with torch.no_grad():
        g = torch.Generator().manual_seed(9)
        for _ in range(100):
            x = torch.randint(256, (2, 7), generator=g)
            y = x.clone(); y[:, 4:] = torch.randint(256, (2, 3), generator=g)
            assert torch.equal(m(x)[:, :4], m(y)[:, :4])
            assert torch.equal(m(x)[:, :4], m(x[:, :4]))


def test_seed_replay_and_exception_rollback():
    p = torch.nn.Parameter(torch.tensor([1., -2., 3.]))
    q = torch.nn.Parameter(p.detach().clone())
    def objective(x):
        assert not torch.is_grad_enabled()
        return x.square().sum()
    assert mezo([p], lambda: objective(p), 47) == mezo([q], lambda: objective(q), 47)
    assert torch.equal(p, q)
    saved = p.detach().clone()
    with pytest.raises(ValueError, match='nonfinite'):
        mezo([p], lambda: float('nan'), 21)
    assert torch.equal(saved, p)
    assert p.grad is None


def test_ridge_streaming_anchor_and_int8():
    g = torch.Generator().manual_seed(12)
    x = torch.randn(40, 4, generator=g, dtype=torch.float64)
    y = torch.randn(40, 3, generator=g, dtype=torch.float64)
    a = torch.eye(4, dtype=torch.float64)
    z = torch.ones(4, 3, dtype=torch.float64)
    r = Ridge(4, 3)
    for h, t in zip(x.split(7), y.split(7)):
        r.add(h, t)
    r.add(a, z, anchor=True)
    w = r.solve(.01, 100.)
    direct = torch.linalg.solve(x.T @ x / 40 + 100 * a.T @ a / 4 + .01 * torch.eye(4, dtype=x.dtype), x.T @ y / 40 + 100 * a.T @ z / 4).T
    torch.testing.assert_close(w, direct, rtol=1e-12, atol=1e-12)
    assert (a @ w.T - z).square().mean() < (a @ r.solve(.01, 0).T - z).square().mean()
    model = ByteMLP()
    for p in model.parameters():
        if p.ndim != 2:
            continue
        packed = pack_int8(p)
        buf = io.BytesIO(); torch.save(packed, buf); buf.seek(0)
        loaded = torch.load(buf, weights_only=True)
        assert all(torch.equal(u, v) for u, v in zip(packed, loaded))
        assert torch.equal(unpack_int8(packed), unpack_int8(loaded))
        assert all(torch.equal(u, v) for u, v in zip(packed, pack_int8(unpack_int8(loaded))))


def test_guard_rejects_and_restores():
    a, guard, _, d, _ = data(1)
    m = warm(1, a)
    h = Hybrid(m, a, guard, k=1)
    saved = [p.detach().clone() for p in m.parameters()]
    def bad(_):
        with torch.no_grad():
            m.readout.weight.zero_()
    with patch.object(h, 'ridge', bad):
        assert not h.step(d, 2, mode='ridge')
    assert h.rejected == 1
    assert all(torch.equal(x, p) for x, p in zip(saved, m.parameters()))


@pytest.mark.parametrize('seed', [11, 23, 37, 53, 71])
def test_comparison(seed):
    a, guard, anchor_test, d, heldout = data(seed)
    base = warm(seed, a)
    with torch.no_grad():
        base_anchor = float(bpb(base, anchor_test))
        base_target = float(bpb(base, heldout))
        base_guard = float(bpb(base, guard))
    print(f'BASE {seed} target={base_target:.6f} anchor={base_anchor:.6f}')
    for mode in ('adamw', 'mezo', 'ridge', 'hybrid'):
        m = copy.deepcopy(base)
        start = time.perf_counter()
        if mode == 'adamw':
            ps = [p for p in m.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(ps, lr=.01)
            accepted = rejected = 0
            for _ in range(40):
                saved = [p.detach().clone() for p in ps]
                state = copy.deepcopy(opt.state_dict())
                opt.zero_grad(set_to_none=True)
                bpb(m, d).backward(); opt.step()
                with torch.no_grad():
                    if float(bpb(m, guard)) - base_guard <= .01:
                        accepted += 1
                    else:
                        for p, v in zip(ps, saved): p.copy_(v)
                        opt.load_state_dict(state); rejected += 1
            opt.zero_grad(set_to_none=True)
            solves = 0
        else:
            h = Hybrid(m, a, guard)
            with patch.object(torch.Tensor, 'backward', side_effect=AssertionError('forbidden')), patch.object(torch.autograd, 'grad', side_effect=AssertionError('forbidden')):
                for i in range(1 if mode == 'ridge' else 40):
                    h.step(d, seed * 1000 + i, mode=mode)
            accepted, rejected, solves = h.accepted, h.rejected, h.solves
            assert all(p.grad is None for p in m.parameters())
        elapsed = time.perf_counter() - start
        with torch.no_grad():
            score = float(bpb(m, heldout)); drift = float(bpb(m, anchor_test)) - base_anchor
            guard_drift = float(bpb(m, guard)) - base_guard
            rate = pass_rate(m, heldout)
        assert math.isfinite(score) and math.isfinite(drift) and elapsed > 0
        assert guard_drift <= .01 + 1e-7
        assert 0 <= rate <= 1
        assert accepted + rejected == (1 if mode == 'ridge' else 40)
        print(f'RESULT {seed} {mode} {score:.6f} {rate:.6f} {drift:+.6f} {guard_drift:+.6f} {elapsed:.6f} {accepted} {rejected} {solves}')
