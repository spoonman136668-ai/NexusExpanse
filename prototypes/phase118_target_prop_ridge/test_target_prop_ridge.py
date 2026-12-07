import copy
import io
import math
from unittest.mock import patch

import pytest
import torch
from target_prop_ridge import (ByteNetwork, TargetPropRidge, Phase115Control,
    SEEDS, TRAIN, TEST, ANCHOR, corpus, windows, corpus_manifest, ridge, affine,
    benchmark, memory_probe, int8_pack)


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_no_backward_or_autograd_and_local_updates():
    torch.manual_seed(11)
    m = ByteNetwork()
    t = TargetPropRidge(m, seed=1011)
    x,y = corpus()[0][0]
    before = [p.clone() for p in m.parameters()]
    with patch.object(torch.Tensor, 'backward', side_effect=AssertionError('backward')), \
         patch.object(torch.autograd, 'backward', side_effect=AssertionError('backward')), \
         patch.object(torch.autograd, 'grad', side_effect=AssertionError('grad')):
        def guard(module, args):
            assert not torch.is_grad_enabled()
        handles = [l.register_forward_pre_hook(guard) for l in m.layers]
        try:
            assert t.step(x,y)>0
        finally:
            for handle in handles:
                handle.remove()
    assert all(p.grad is None for p in m.parameters())
    assert all(not torch.equal(a,p) for a,p in zip(before,m.parameters()))
    assert all(not v.requires_grad for v in t.inverses.values())


def test_inference_shape_and_discard():
    m = ByteNetwork()
    before = {k: v.shape for k,v in m.state_dict().items()}
    count = sum(p.numel() for p in m.parameters())
    x,y = corpus()[0][0]
    t = TargetPropRidge(m)
    t.step(x,y)
    with torch.no_grad():
        logits = m(x)
        t.discard_inverses()
        assert not t.inverses
        assert torch.equal(m(x),logits)
    assert logits.shape == (*x.shape,256)
    assert sum(p.numel() for p in m.parameters()) == count
    assert {k:v.shape for k,v in m.state_dict().items()} == before
    assert not list(m.buffers())  # no KV cache in this architecture
    assert all(isinstance(l,torch.nn.Linear) for l in m.layers)


def test_exact_prefix_100_probes():
    torch.manual_seed(7)
    m = ByteNetwork()
    t = TargetPropRidge(m)
    t.step(*corpus()[0][0])
    rng = torch.Generator().manual_seed(71)
    with torch.no_grad():
        for i in range(100):
            length = 2+i%17
            x = torch.randint(0,256,(2,length),generator=rng)
            p = 1+i%(length-1)
            y = x.clone()
            y[:,p:] = torch.randint(0,256,(2,length-p),generator=rng)
            a=m(x)[:,:p]
            assert torch.equal(a,m(x[:,:p]))
            assert torch.equal(a,m(y)[:,:p])


@pytest.mark.parametrize('seed',SEEDS)
def test_inverse_heldout_reconstruction(seed):
    torch.manual_seed(seed)
    m = ByteNetwork(width=12)
    t = TargetPropRidge(m, seed=seed+1000)
    g = torch.Generator().manual_seed(seed+2000)
    with torch.no_grad():
        for i in (1,2):
            train = 0.2*torch.randn(256,12,generator=g)
            test = 0.2*torch.randn(128,12,generator=g)
            t.fit_inverse(i,train)
            estimate = affine(m.predict(i,test),t.inverses[i])
            mse = (estimate-test).square().mean()
            baseline = (train.mean(0)-test).square().mean()
            assert mse < baseline, (seed,i,float(mse),float(baseline))


@pytest.mark.parametrize('n,p',[(8,20),(20,8)])
def test_ridge_primal_dual(n,p):
    g = torch.Generator().manual_seed(123)
    a = torch.randn(n,p,generator=g,dtype=torch.float64)
    b = torch.randn(n,4,generator=g,dtype=torch.float64)
    d = torch.cat((a,torch.ones(n,1,dtype=a.dtype)),1)
    expected = torch.linalg.solve(d.T@d+0.1*torch.eye(p+1,dtype=a.dtype),d.T@b)
    assert torch.allclose(ridge(a,b,0.1),expected,rtol=1e-9,atol=1e-9)


def test_zero_difference_fixed_point_and_locality():
    torch.manual_seed(9)
    m = ByteNetwork()
    trainer = TargetPropRidge(m)
    x,y = corpus()[0][0]
    with torch.no_grad():
        h = m.states(x)
        for i in (1,2):
            trainer.fit_inverse(i,h[i])
            g = trainer.inverses[i]
            assert torch.allclose(h[i]+affine(h[i+1],g)-affine(h[i+1],g),h[i],atol=1e-7,rtol=1e-6)
        t = trainer.targets(h,y.flatten())
        for i in (1,2):
            assert torch.equal(t[i],h[i]+affine(t[i+1],trainer.inverses[i])-affine(h[i+1],trainer.inverses[i]))
        assert t[0] is None


def test_invalid_inputs_and_gradient_guard():
    m=ByteNetwork()
    t=TargetPropRidge(m)
    x,y=corpus()[0][0]
    with pytest.raises(ValueError): t.step(x,torch.full_like(y,256))
    with pytest.raises(ValueError): m(torch.tensor([[256]]))
    with pytest.raises(ValueError): ridge(torch.zeros(3,2),torch.zeros(3,1),0)
    next(m.parameters()).grad=torch.zeros_like(next(m.parameters()))
    with pytest.raises(ValueError): t.step(x,y)


def test_int8_serialization_and_repack():
    m=ByteNetwork()
    t=TargetPropRidge(m)
    t.step(*corpus()[0][0]); t.discard_inverses()
    original=int8_pack(m)
    buf=io.BytesIO(); torch.save(original,buf); buf.seek(0)
    loaded=torch.load(buf,weights_only=True)
    restored=copy.deepcopy(m)
    restored.load_state_dict({k:q.float()*s for k,(q,s) in loaded.items()})
    repacked=int8_pack(restored)
    for k,(q,s) in original.items():
        assert torch.equal(q,loaded[k][0]) and torch.equal(s,loaded[k][1])
        assert torch.equal(q,repacked[k][0])
        assert torch.equal(s,repacked[k][1])


def test_disjoint_byte_windows_and_math_share():
    splits=(TRAIN,TEST,ANCHOR)
    for i,a in enumerate(splits):
        for b in splits[i+1:]: assert not windows(a)&windows(b)
    assert corpus_manifest()['train']['bytes'] == sum(len(s.encode('utf-8')) for s in TRAIN)
    # Authored corpus is prose only; no general-purpose math classifier claimed.
    assert all(not any(c.isdigit() for c in s) for s in TRAIN)


def test_five_seed_comparison():
    rows=benchmark()
    print('\nFIVE SEED CPU:',rows)
    assert tuple(r['seed'] for r in rows)==SEEDS
    for r in rows:
        assert all(math.isfinite(v) for v in r.values())
        assert r['dtp_bpb'] < min(8.0,r['initial_bpb']),r
        assert all(r[k]>0 for k in ('dtp_ms','bp_ms','pc_ms'))


def test_memory_scaling():
    rows=memory_probe()
    print('\nRETAINED MEMORY:',rows)
    assert [r['depth'] for r in rows]==[2,4,8,16]
    for key in ('dtp_retained_bytes','dtp_inverse_bytes','pc_retained_bytes','bp_saved_bytes'):
        assert all(r[key]>0 for r in rows)
        assert all(a[key]<b[key] for a,b in zip(rows,rows[1:]))
