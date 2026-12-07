import io
import json
import statistics
import time
import pytest
import torch
from torch import nn
from late_layer_early_exit import ByteDecoder

SEEDS = (11, 23, 37, 53, 71)
TAUS = (.90, .95, .98, .99)


@pytest.fixture(autouse=True, scope='module')
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def model(seed=11, stress=False):
    torch.manual_seed(seed)
    m = ByteDecoder().eval()
    if stress:
        # Deliberately overconfident negative control, not a trained checkpoint.
        with torch.no_grad():
            m.lm_head.weight.mul_(32)
    return m


def assert_bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def test_flag_off_and_weights_cache():
    m = model()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    params = sum(p.numel() for p in m.parameters())
    a, _, ca = m.decode(b'byte test')
    b, n, cb = m.decode(b'byte test', enabled=False, tau=0, exit_layer=1)
    assert n == 0
    assert_bits(a, b)
    assert_bits(ca.k, cb.k)
    assert_bits(ca.v, cb.v)
    _, n, cc = m.decode(b'byte test', enabled=True, tau=0)
    assert n == 4 * len(b'byte test')
    assert ca.nbytes == cc.nbytes == 2 * 16 * 128 * 32 * 4
    assert sum(p.numel() for p in m.parameters()) == params
    assert before.keys() == m.state_dict().keys()
    for k, v in m.state_dict().items():
        assert_bits(v, before[k])


@pytest.mark.parametrize('enabled,tau', [(False,.98), (True,0), (True,.98)])
def test_prefix_causality(enabled, tau):
    m = model(stress=True)
    rng = torch.Generator().manual_seed(123)
    for _ in range(100):
        p = bytes(torch.randint(256, (3,), generator=rng).tolist())
        s = bytes(torch.randint(256, (2,), generator=rng).tolist())
        a, _, _ = m.decode(p, enabled=enabled, tau=tau)
        b, _, _ = m.decode(p+s, enabled=enabled, tau=tau)
        assert_bits(a, b[:len(p)])


def test_mixed_cache_and_skipped_ffn():
    m = model()
    c = m.new_cache()
    calls = [0]*16
    def count(i):
        def hook(*_):
            calls[i] += 1
        return hook
    hooks = [b.ff.register_forward_hook(count(i)) for i,b in enumerate(m.blocks)]
    try:
        # Independently reconstruct exit hidden and expected upper K/V.
        ref = m.new_cache()
        with torch.no_grad():
            h = m.embed.weight[65] + m.position.weight[0]
            for i in range(12):
                h = m.blocks[i].step(h, ref, i)
            expected = m.logits(h)
        calls[:] = [0]*16
        logits, n = m.step(65, c, enabled=True, tau=0)
        assert n == 4 and c.length == 1
        assert_bits(logits, expected)
        assert calls == [1]*12 + [0]*4
        for i in range(12,16):
            z = m.blocks[i].norm(h)
            assert_bits(c.k[i,0], m.blocks[i].k(z))
            assert_bits(c.v[i,0], m.blocks[i].v(z))
        old_k, old_v = c.k[:,0].clone(), c.v[:,0].clone()
        # A subsequent fallback must use the approximate historical K/V, not erase it.
        logits, n = m.step(66, c, enabled=True, tau=1)
        assert n == 0 and c.length == 2 and torch.isfinite(logits).all()
        assert calls == [2]*12 + [1]*4
        assert_bits(c.k[:,0], old_k)
        assert_bits(c.v[:,0], old_v)
        assert c.k[:,1].abs().sum(dim=-1).min() > 0
        assert c.v[:,1].abs().sum(dim=-1).min() > 0
        assert torch.count_nonzero(c.k[:,2:]) == 0
        assert torch.count_nonzero(c.v[:,2:]) == 0
        # Replay the same policy schedule from scratch.
        replay = m.new_cache()
        m.step(65, replay, enabled=True, tau=0)
        b, _ = m.step(66, replay, enabled=True, tau=1)
        assert_bits(logits, b)
        assert_bits(c.k, replay.k)
        assert_bits(c.v, replay.v)
        full, _, fc = m.decode(b'AB')
        assert not torch.equal(c.k[13:,0], fc.k[13:,0])
        assert not torch.equal(logits, full[-1])
    finally:
        for hook in hooks:
            hook.remove()


def test_no_exit_fallback():
    m = model()
    a, _, ca = m.decode(b'fallback')
    b, n, cb = m.decode(b'fallback', enabled=True, tau=1)
    assert n == 0
    assert_bits(a,b)
    assert_bits(ca.k,cb.k)
    assert_bits(ca.v,cb.v)


def test_int8_round_trip():
    # Actual PyTorch dynamic INT8 linear kernels; not the Nexus custom codec.
    if not any(x in torch.backends.quantized.supported_engines for x in ('x86','fbgemm','qnnpack')):
        pytest.fail('INT8 backend unavailable')
    def quantized():
        return torch.ao.quantization.quantize_dynamic(model(), {nn.Linear}, dtype=torch.qint8)
    q = quantized()
    buffer = io.BytesIO()
    torch.save(q.state_dict(), buffer)
    buffer.seek(0)
    r = quantized()
    r.load_state_dict(torch.load(buffer, weights_only=True))
    for name, module in q.named_modules():
        if isinstance(module, torch.ao.nn.quantized.dynamic.Linear):
            a, b = module.weight(), r.get_submodule(name).weight()
            assert_bits(a.int_repr(), b.int_repr())
            assert a.q_scale() == b.q_scale() and a.q_zero_point() == b.q_zero_point()
    for enabled,tau in [(False,.98),(True,0),(True,.98)]:
        a,n,ca = q.decode(b'int8',enabled=enabled,tau=tau)
        b,m,cb = r.decode(b'int8',enabled=enabled,tau=tau)
        assert n == m
        assert_bits(a,b)
        assert_bits(ca.k,cb.k)
        assert_bits(ca.v,cb.v)
    a,_,_ = q.decode(b'int8')
    b,_,_ = q.decode(b'int8',enabled=False,tau=0)
    assert_bits(a,b)


def test_input_guards():
    m = model()
    for byte in (-1,256,True,1.5):
        with pytest.raises(ValueError):
            m.step(byte,m.new_cache())
    with pytest.raises(ValueError):
        m.step(0,m.new_cache(),enabled=True,tau=float('nan'))


def sweep():
    rows = []
    for stress in (False, True):
        for seed in SEEDS:
            m = model(seed,stress)
            g = torch.Generator().manual_seed(seed+1000)
            data = bytes(torch.randint(256,(48,),generator=g).tolist())
            baseline,_,_ = m.decode(data)
            for tau in TAUS:
                opts = dict(enabled=True,tau=tau)
                candidate,n,_ = m.decode(data,**opts)
                base_times, exit_times = [],[]
                # Paired, alternating order, warm paths, full cache allocation included.
                for trial in range(3):
                    for mode in ((False,True) if trial%2==0 else (True,False)):
                        start = time.perf_counter()
                        m.decode(data,**(opts if mode else {}))
                        (exit_times if mode else base_times).append(time.perf_counter()-start)
                b,e = statistics.median(base_times),statistics.median(exit_times)
                rows.append(dict(stress=stress,seed=seed,tau=tau,
                    skipped_pct=100*n/(len(data)*16),
                    agreement_pct=100*(candidate.argmax(-1)==baseline.argmax(-1)).float().mean().item(),
                    base_ms_per_byte=1000*b/len(data),exit_ms_per_byte=1000*e/len(data),speedup=b/e))
    return rows


def test_five_seed_sweep():
    rows = sweep()
    assert len(rows)==40
    for row in rows:
        assert 0 <= row['skipped_pct'] <= 25
        assert 0 <= row['agreement_pct'] <= 100
        assert row['speedup'] > 0
    print('PHASE128_SWEEP='+json.dumps(rows,sort_keys=True))


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(json.dumps(sweep(),indent=2))
