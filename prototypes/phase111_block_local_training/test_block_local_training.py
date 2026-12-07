import copy
import hashlib
import io
import math
import time

import pytest
import torch

from block_local_training import ByteLM, Trainer, SavedPeak, ce, pack_int8, load_int8


@pytest.fixture(autouse=True)
def cpu_single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def pair():
    torch.manual_seed(7)
    m = ByteLM()
    return m, torch.randint(0, 256, (4, 33))


def test_gradient_isolation_and_negative_control():
    m, data = pair()
    global_model = copy.deepcopy(m)
    seen = []
    def audit(i, model, exits):
        seen.append(i)
        for j, group in enumerate(model.groups()):
            assert all(p.grad is None for p in group) if i != j else all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in group)
        for j, head in enumerate(exits):
            assert all(p.grad is None for p in head.parameters()) if i != j else all(
                p.grad is not None for p in head.parameters())
    tr = Trainer(m, True)
    before = [p.detach().clone() for p in m.parameters()]
    tr.step(data[:, :-1], data[:, 1:], audit)
    assert seen == [0, 1, 2, 3]
    assert all(not torch.equal(a, b) for a, b in zip(before, m.parameters())
               if a.ndim > 1)
    def global_audit(i, model, exits):
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.groups()[0])
    Trainer(global_model).step(data[:, :-1], data[:, 1:], global_audit)
    assert tr.donor_forward_calls == 0


def test_saved_peak():
    m, data = pair()
    peaks = []
    for enabled in (False, True):
        model = copy.deepcopy(m)
        tr = Trainer(model, enabled)
        meter = SavedPeak(model, tr.exits)
        with meter.hooks():
            tr.step(data[:, :-1], data[:, 1:])
        assert meter.live == 0 and not meter.refs
        peaks.append(meter.peak)
    print(f'SAVED_PEAK global={peaks[0]} local={peaks[1]} ratio={peaks[0]/peaks[1]:.6f}')
    assert peaks[0] >= 2 * peaks[1] > 0


def test_meter_deduplicates_and_releases():
    m = SavedPeak()
    x = torch.ones(16, requires_grad=True)
    with m.hooks():
        y = (x*x).sum()
        assert m.live == x.untyped_storage().nbytes()
        y.backward(retain_graph=True)
        assert m.live == 64
        y.backward()
        assert m.live == 0


def test_inference_and_flag_off():
    m, data = pair()
    other = copy.deepcopy(m)
    names = list(m.state_dict())
    pcount = sum(p.numel() for p in m.parameters())
    local = Trainer(m, True)
    assert list(m.state_dict()) == names
    assert sum(p.numel() for p in m.parameters()) == pcount
    assert not any('exit' in n or 'cache' in n for n in names)
    assert len(local.exits) == 3
    with torch.no_grad():
        assert torch.equal(m(data[:, :-1]), other(data[:, :-1]))
    tr = Trainer(m, False)
    opt = torch.optim.AdamW(other.parameters(), lr=.002)
    for _ in range(2):
        tr.step(data[:, :-1], data[:, 1:])
        opt.zero_grad(set_to_none=True)
        ce(other(data[:, :-1]), data[:, 1:]).backward()
        opt.step()
    assert not tr.exits and tr.donor_forward_calls == 0
    assert all(torch.equal(v, other.state_dict()[k]) for k, v in m.state_dict().items())
    assert torch.equal(m(data[:, :-1]), other(data[:, :-1]))


@pytest.mark.parametrize('trained', [False, True])
def test_prefix_causality(trained):
    m, data = pair()
    if trained:
        Trainer(m, True).step(data[:, :-1], data[:, 1:])
    m.eval()
    gen = torch.Generator().manual_seed(111)
    with torch.no_grad():
        for i in range(100):
            x = torch.randint(0, 256, (2, 32), generator=gen)
            k = 1 + i % 31
            changed = x.clone()
            changed[:, k:] = torch.randint(0, 256, (2, 32-k), generator=gen)
            expected = m(x)[:, :k]
            assert torch.equal(expected, m(changed)[:, :k])
            assert torch.equal(expected, m(x[:, :k]))


def test_int8_roundtrip():
    m, data = pair()
    Trainer(m, True).step(data[:, :-1], data[:, 1:])
    payload = pack_int8(m)
    buf = io.BytesIO()
    torch.save(payload, buf)
    buf.seek(0)
    restored = torch.load(buf, weights_only=True)
    a, b = load_int8(copy.deepcopy(m), payload), load_int8(copy.deepcopy(m), restored)
    repacked = pack_int8(b)
    for k, (q, s) in payload.items():
        assert q.dtype == torch.int8
        assert torch.equal(q, restored[k][0]) and torch.equal(s, restored[k][1])
        assert torch.equal(q, repacked[k][0]) and torch.equal(s, repacked[k][1])
    assert torch.equal(a(data[:, :-1]), b(data[:, :-1]))


def corpus():
    train = b''.join(f'The {a} rested near the {b} at dawn.\n'.encode() for a in
                     ('wren', 'fox', 'moth', 'hare') for b in ('oak', 'pond', 'barn', 'gate'))
    held = b''.join(f'A {a} wandered past a {b} before dusk.\n'.encode() for a in
                    ('seal', 'deer', 'owl', 'lynx') for b in ('rock', 'hill', 'path', 'fern'))
    def windows(s):
        return {s[i:i+32] for i in range(len(s)-31)}
    assert not windows(train) & windows(held)
    return train, held


def test_five_seed_bpb_smoke():
    train, held = corpus()
    print('CORPUS', hashlib.sha256(train).hexdigest(), hashlib.sha256(held).hexdigest())
    tr, ev = [torch.tensor(list(x), dtype=torch.long).unfold(0, 33, 1) for x in (train, held)]
    gaps = []
    for seed in (11, 22, 33, 44, 55):
        torch.manual_seed(seed)
        base = ByteLM()
        rng = torch.Generator().manual_seed(seed)
        batches = tr[torch.randint(len(tr), (24, 4), generator=rng)]
        hold = ev[::16]
        results = []
        for enabled in (False, True):
            model = copy.deepcopy(base)
            trainer = Trainer(model, enabled)
            start = time.perf_counter()
            for batch in batches:
                trainer.step(batch[:, :-1], batch[:, 1:])
            elapsed = time.perf_counter()-start
            model.eval()
            with torch.no_grad():
                bpb = ce(model(hold[:, :-1]), hold[:, 1:]).item()/math.log(2)
            assert math.isfinite(bpb) and elapsed > 0 and trainer.donor_forward_calls == 0
            results.append((bpb, elapsed))
        gap = results[1][0]-results[0][0]
        gaps.append(gap)
        print(f'SEED {seed} global={results[0][0]:.6f} local={results[1][0]:.6f} '
              f'gap={gap:+.6f} global_s={results[0][1]:.4f} local_s={results[1][1]:.4f}')
    print(f'MEAN_GAP {sum(gaps)/5:+.6f}')
    assert len(gaps) == 5
