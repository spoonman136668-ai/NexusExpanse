"""Engineering tests and a fixed-budget, non-promotional five-seed diagnostic."""
import copy
import hashlib
import io
import json
import math
import random
import time

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from dual_speed_synapses import (ByteBrain, DualSpeedLinear, anchor_covariance,
    clear_fast, consolidate, enable_dual, export, null_filter, pack_int8, unpack_int8)


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def make(seed=0):
    torch.manual_seed(seed)
    return ByteBrain()


def ids(seed=0):
    return torch.randint(256, (2, 32), generator=torch.Generator().manual_seed(seed))


def test_collapse_and_kv():
    base = make().eval()
    dual = enable_dual(base)
    x = ids()
    assert torch.equal(base(x), dual(x))
    with torch.no_grad():
        dual.head.fast.normal_(0, .01)
    merged = export(dual)
    y, kv = dual(x, True)
    z, mkv = merged(x, True)
    _, bkv = base(x, True)
    assert torch.equal(y, z)
    assert type(merged.head) is nn.Linear
    assert list(base.state_dict()) == list(merged.state_dict())
    assert sum(p.numel() for p in base.parameters()) == sum(p.numel() for p in merged.parameters())
    assert all(a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b) for a,b in zip(kv,mkv))
    assert sum(t.numel()*t.element_size() for t in mkv) == sum(t.numel()*t.element_size() for t in bkv)
    assert not any('fast' in k or 'slow' in k for k in merged.state_dict())
    assert merged.donor_forward_calls == 0
    print('EXPORT',sum(p.numel() for p in merged.parameters()),'KV bytes',sum(t.numel()*t.element_size() for t in mkv))


@torch.no_grad()
def test_prefix_and_int8():
    dual = enable_dual(make())
    dual.head.fast.normal_(0, .01)
    m = export(dual)
    for i in range(100):
        x = ids(i); t = 1 + i % 31
        y = x.clone(); y[:,t:] = 255-y[:,t:]
        for model in (dual,m):
            assert torch.equal(model(x)[:,:t], model(y)[:,:t])
            assert torch.equal(model(x)[:,:t], model(x[:,:t]))
    p = pack_int8(m)
    buf = io.BytesIO(); torch.save(p,buf); buf.seek(0)
    loaded = torch.load(buf,weights_only=True)
    a = unpack_int8(make(),p).eval(); b = unpack_int8(make(),loaded).eval()
    again = pack_int8(b)
    for name in p:
        for j in (0,1):
            assert torch.equal(p[name][j],loaded[name][j])
            assert torch.equal(p[name][j],again[name][j])
    assert torch.equal(a(ids()),b(ids()))
    with pytest.raises(ValueError): m(torch.tensor([[256]]))


def test_projection_and_success():
    layer = DualSpeedLinear(nn.Linear(3,2,bias=False))
    cov = anchor_covariance(torch.tensor([[1.,0.,0.],[-1.,0.,0.]]))
    p = null_filter(cov)
    assert torch.allclose(p.diag(), torch.tensor([.001/1.001,1.,1.],dtype=torch.float64))
    with torch.no_grad(): layer.fast.fill_(1.)
    old = layer.slow.clone(); expected = old + (layer.fast.double() @ p).float()
    result = consolidate(layer,cov,lambda c: 1.005,1.)
    assert result.accepted and torch.equal(layer.slow,expected) and torch.count_nonzero(layer.fast)==0
    assert not layer.slow.requires_grad
    with pytest.raises(ValueError): null_filter(-torch.eye(3))
    with pytest.raises(ValueError): null_filter(cov,0)


def test_atomic_rollback_and_optimizer():
    layer = DualSpeedLinear(nn.Linear(3,2))
    opt = torch.optim.AdamW([layer.fast],lr=.01)
    layer(torch.ones(1,3)).sum().backward(); opt.step()
    before = {k:v.clone() for k,v in layer.state_dict().items()}
    moments = {k:v.clone() for k,v in opt.state[layer.fast].items()}
    grad = layer.fast.grad.clone()
    cov = torch.zeros(3,3)
    def raises(candidate): raise RuntimeError('guard failed')
    with pytest.raises(RuntimeError): consolidate(layer,cov,raises,2.)
    for score in (2.011,float('nan'),float('inf')):
        r = consolidate(layer,cov,lambda c: score,2.)
        assert not r.accepted
    assert all(torch.equal(v,layer.state_dict()[k]) for k,v in before.items())
    assert all(torch.equal(v,opt.state[layer.fast][k]) for k,v in moments.items())
    assert torch.equal(layer.fast.grad,grad)
    assert consolidate(layer,cov,lambda c:2.,2.).accepted
    clear_fast(layer,opt)
    assert layer.fast not in opt.state and layer.fast.grad is None


def test_cumulative_guard_real_bpb():
    m = enable_dual(make())
    x = ids(); target = x[:,1:]
    def score(head):
        h,_ = m.features(x[:,:-1])
        return F.cross_entropy(head(h)[:,:target.shape[1]].flatten(0,1),target.flatten()).item()/math.log(2)
    warm = score(m.head)
    with torch.no_grad():
        m.head.fast.zero_(); m.head.fast[0].fill_(0.)
        # Force an incorrect class via a direction aligned with a real hidden state.
        h,_ = m.features(x[:,:-1]); wrong = (target[0,0].item()+1)%256
        m.head.fast[wrong].copy_(h[0,0]*100)
    before = m.head.fast.clone()
    r = consolidate(m.head,torch.zeros(m.width,m.width),score,warm)
    assert not r.accepted and r.drift>.01 and torch.equal(before,m.head.fast)


def corpus():
    templates = ('item {a}: color {b}; label {c};',
                 'def {a}({b}): return {c} + {b}',
                 'please sort {a}, then list {b} {c}')
    def records(domain, split, n):
        rng = random.Random(1900+100*domain+split)
        def word(): return ''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(8))
        return [templates[domain].format(a=word(),b=word(),c=word()).encode()[:33] for _ in range(n)]
    raw = {'old_train':records(0,0,96),'cov':records(0,1,24),'guard':records(0,2,24),
           'anchor':records(0,3,48),'code_train':records(1,0,96),'code_eval':records(1,1,48),
           'instruction_train':records(2,0,96),'instruction_eval':records(2,1,48)}
    windows = set()
    for rows in raw.values():
        assert all(len(r)==33 for r in rows) and len(set(rows))==len(rows)
        stream = b'\n'.join(rows); w = {stream[i:i+32] for i in range(len(stream)-31)}
        assert not windows & w
        windows |= w
    hashes = {k:hashlib.sha256(b'\n'.join(v)).hexdigest() for k,v in raw.items()}
    return {k:torch.tensor([list(r) for r in v]) for k,v in raw.items()},hashes


def batch(rows,seed,step):
    g = torch.Generator().manual_seed(100000*seed+step)
    return rows[torch.randint(len(rows),(8,),generator=g)]


def loss(m,r):
    return F.cross_entropy(m(r[:,:-1]).flatten(0,1),r[:,1:].flatten())


@torch.no_grad()
def bpb(m,r): return loss(m,r).item()/math.log(2)


def step(m,opt,r,dual=False):
    opt.zero_grad(set_to_none=True)
    l = loss(m,r)
    if dual: l = l + .1*m.head.penalty()
    l.backward(); opt.step()


def experiment(seed,data):
    base = make(seed)
    opt = torch.optim.AdamW(base.parameters(),lr=.003)
    for i in range(100): step(base,opt,batch(data['old_train'],seed,i))
    base.eval().requires_grad_(False)
    warm = bpb(base,data['anchor']); guard = bpb(base,data['guard'])
    with torch.no_grad():
        h,_ = base.features(data['cov'][:,:-1]); cov = anchor_covariance(h)
    out = {}
    for dual in ([False,True] if seed%2==0 else [True,False]):
        m = enable_dual(base) if dual else copy.deepcopy(base)
        if not dual: m.head.weight.requires_grad_(True)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.015 if dual else .003)
        stages=[]; start=time.perf_counter()
        for domain_i,domain in enumerate(('code','instruction')):
            target=data[domain+'_eval']; curve=[]; sleeps=[]
            for i in range(40):
                step(m,opt,batch(data[domain+'_train'],seed,100+40*domain_i+i),dual)
                if (i+1)%10==0:
                    if dual:
                        def guard_score(head):
                            with torch.no_grad():
                                h,_=m.features(data['guard'][:,:-1])
                                return F.cross_entropy(head(h).flatten(0,1),data['guard'][:,1:].flatten()).item()/math.log(2)
                        r=consolidate(m.head,cov,guard_score,guard)
                        sleeps.append({'accepted':r.accepted,'drift':r.drift})
                        # Rejection is atomic; discard is a separate policy decision.
                        clear_fast(m.head,opt)
                    curve.append(bpb(m,target))
            stages.append(dict(domain=domain,curve=curve,anchor_drift=bpb(m,data['anchor'])-warm,
                               code=bpb(m,data['code_eval']),instruction=bpb(m,data['instruction_eval']),sleeps=sleeps))
        out['dual' if dual else 'adamw']=dict(stages=stages,seconds=time.perf_counter()-start,
              steps=80,training_bytes=80*8*33,math_share=0.,donor_calls=m.donor_forward_calls)
    return dict(seed=seed,warm_anchor=warm,warm_guard=guard,**out)


@pytest.mark.parametrize('seed',range(5))
def test_sequential_benchmark(seed):
    data,hashes=corpus(); result=experiment(seed,data)
    for name in ('dual','adamw'):
        a=result[name]; assert a['steps']==80 and a['math_share']<=.15 and a['donor_calls']==0
        for s in a['stages']:
            assert all(math.isfinite(v) for v in s['curve']+[s['anchor_drift'],s['code'],s['instruction']])
            assert all(not r['accepted'] or r['drift']<=.01 for r in s['sleeps'])
    print('BENCH '+json.dumps(dict(corpus_sha256=hashes,**result),sort_keys=True))
