"""Standalone CPU reference tests. Synthetic results are not production science."""
import hashlib
import json
import math
import random
import statistics
import time

import pytest
import torch
import torch.nn.functional as F
from hybrid_ssm_byte_stem import (AllAttentionStem, ByteModel, HybridSSMByteStem,
    expected_stem_bytes, load_int8, pack_int8, stem_cache_bytes)


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


@torch.no_grad()
def test_prefix_100_probes():
    torch.manual_seed(144)
    model = ByteModel(16,2,12).eval()
    rng = torch.Generator().manual_seed(14401)
    max_diff = 0.
    for i in range(100):
        n=2+i%19; p=1+i%(n-1)
        x=torch.randint(256,(1,n),generator=rng)
        alternate=torch.cat((x[:,:p],(x[:,p:]+113)%256),1)
        full,_=model(x,chunk_size=7); short,_=model(x[:,:p],chunk_size=3)
        changed,_=model(alternate,chunk_size=5)
        max_diff=max(max_diff,(full[:,:p]-short).abs().max().item(),(full[:,:p]-changed[:,:p]).abs().max().item())
    print('prefix probes=100 max_abs=',max_diff)
    assert max_diff==0.


@pytest.mark.parametrize('hybrid',[True,False])
@torch.no_grad()
def test_streaming_and_boundaries(hybrid):
    torch.manual_seed(144)
    m=ByteModel(16,2,12,hybrid).eval(); x=torch.randint(256,(2,37))
    full,fc=m(x,chunk_size=8); c=None; outputs=[]
    for i in range(x.shape[1]):
        y,c=m.step(x[:,i],c); outputs.append(y)
    delta=(full-torch.stack(outputs,1)).abs().max().item()
    print('streaming max_abs',hybrid,delta)
    assert delta<=1e-5
    a,ac=m(x[:,:11]); b,bc=m(x[:,11:29],ac,chunk_size=3); d,dc=m(x[:,29:],bc)
    assert torch.equal(full,torch.cat((a,b,d),1))
    assert c.position==dc.position==fc.position==37
    assert all(u.position==9 for u in c.upper)
    for p,q,r in zip(fc.stem+fc.upper,c.stem+c.upper,dc.stem+dc.upper):
        assert p.position==q.position==r.position
        if p.state is not None:
            assert torch.equal(p.state,q.state) and torch.equal(p.state,r.state)
        else:
            assert all(torch.equal(i,j) and torch.equal(i,k) for i,j,k in zip(p.kv,q.kv,r.kv))


@torch.no_grad()
def test_actual_cache_and_fixed_state():
    torch.manual_seed(144)
    a=AllAttentionStem(32,4).eval(); h=HybridSSMByteStem(32,4).eval()
    h.load_state_dict(a.state_dict()); x=torch.randn(1,1024,32)
    _,ac=a(x); _,hc=h(x[:,:17]); before=[c.nbytes() for c in hc[:3]]
    _,hc=h(x[:,17:],hc); aa,hh=stem_cache_bytes(ac),stem_cache_bytes(hc)
    assert before==[c.nbytes() for c in hc[:3]]
    assert all(c.kv is None and c.state.shape==(1,4,8,8) for c in hc[:3])
    assert hc[3].kv[0].shape[2]==1024
    assert aa==expected_stem_bytes(1024,32,4,False)
    assert hh==expected_stem_bytes(1024,32,4,True)
    print(f'cache1024 baseline={aa} hybrid={hh} reduction={1-hh/aa:.8f}')
    assert 1-hh/aa>=.70


@torch.no_grad()
def test_flag_off_bit_parity():
    torch.manual_seed(144)
    a=AllAttentionStem(16,2).eval(); h=HybridSSMByteStem(16,2,False).eval()
    h.load_state_dict(a.state_dict(),strict=True); x=torch.randn(2,23,16)
    y,ac=a(x); z,hc=h(x,chunk_size=5); assert torch.equal(y,z)
    for p,q in zip(ac,hc): assert all(torch.equal(i,j) for i,j in zip(p.kv,q.kv))
    ca,ch=a.empty_cache(),h.empty_cache()
    for t in range(23):
        p,ca=a.step(x[:,t],ca); q,ch=h.step(x[:,t],ch); assert torch.equal(p,q)
    assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in h.parameters())


@pytest.mark.parametrize('hybrid',[True,False])
@torch.no_grad()
def test_int8_repack_and_replay(hybrid):
    torch.manual_seed(144)
    m=ByteModel(16,2,2,hybrid).eval(); n=ByteModel(16,2,2,hybrid).eval()
    blob=pack_int8(m); load_int8(m,blob); load_int8(n,blob)
    assert pack_int8(m)==pack_int8(n)==blob
    x=torch.randint(256,(1,23)); a,_=m(x); b,_=n(x); assert torch.equal(a,b)
    for bad in (blob[:-1],blob+b'x',b'bad'):
        with pytest.raises(ValueError): load_int8(n,bad)
    assert m.donor_forward_calls==n.donor_forward_calls==0


def test_training_gradients_and_invalid_inputs():
    torch.manual_seed(144)
    m=ByteModel(16,2,2); x=torch.randint(256,(2,13)); y,_=m(x,chunk_size=3)
    F.cross_entropy(y[:,:-1].reshape(-1,256),x[:,1:].reshape(-1)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.stem.layers[0].qkv.weight.grad.abs().sum()>0
    for bad in (256,-1):
        with pytest.raises(ValueError): m(torch.tensor([[bad]]))
    h=HybridSSMByteStem(16,2); _,c=h(torch.randn(1,3,16)); h.enabled=False
    with pytest.raises(ValueError): h.step(torch.randn(1,16),c)


DOMAINS=('prose','code','instruction','science','calibration','math')
TEMPLATES=(
    'The {a} traveler read the {b} journal beside {c}.',
    'def f{a}(x):\n    return x + 1{b}\n# case {c}',
    'Sort {a} before {b}; describe {c} in two sentences.',
    'Sample {a} cooled near {b}; record {c} uncertainty.',
    'Evidence {a} is unclear; wait for {b} to confirm {c}.',
    'Let {a} = {b}; square it and compare with {c}.',
)
SEEDS=(149,150,151,152,153)


def corpus(split):
    rng=random.Random({'train':14410,'eval':14411,'anchor':14412}[split]); result={}
    for name,template in zip(DOMAINS,TEMPLATES):
        count=(4 if name=='math' else 8) if split=='train' else (2 if name=='math' else 3)
        result[name]=[template.format(a=f'{rng.randrange(10**8):08d}',b=f'{rng.randrange(10**8):08d}',c=f'{rng.randrange(10**8):08d}').encode() for _ in range(count)]
    return result


def windows(c):
    return {s[i:i+32] for rows in c.values() for s in rows for i in range(len(s)-31)}


def digest(c):
    return hashlib.sha256(json.dumps({k:[r.hex() for r in v] for k,v in c.items()},sort_keys=True).encode()).hexdigest()


@torch.no_grad()
def bpb(m,c):
    result={}
    for domain,rows in c.items():
        total=0.; count=0
        for length in sorted({len(row) for row in rows}):
            x=torch.tensor([list(row) for row in rows if len(row)==length],dtype=torch.long); y,_=m(x[:,:-1]); target=x[:,1:]
            total+=F.cross_entropy(y.reshape(-1,256),target.reshape(-1),reduction='sum').item(); count+=target.numel()
        result[domain]=total/count/math.log(2)
    return result


@torch.no_grad()
def latency(m,seed):
    x=torch.randint(256,(1,80),generator=torch.Generator().manual_seed(seed+19000))
    _,c=m(x[:,:64]); samples=[]
    for r in range(4):
        state=c; t=time.perf_counter()
        for i in range(64,80): _,state=m.step(x[:,i],state)
        elapsed=(time.perf_counter()-t)*1000/16
        if r: samples.append(elapsed)
    return statistics.median(samples)


def test_five_seed_cpu_comparison():
    train,ev,anchor=(corpus(s) for s in ('train','eval','anchor'))
    sets=[windows(c) for c in (train,ev,anchor)]
    assert all(sets) and not any(sets[i]&sets[j] for i in range(3) for j in range(i+1,3))
    allbytes=sum(len(r) for rows in train.values() for r in rows)
    math_share=sum(map(len,train['math']))/allbytes
    assert math_share<=.15
    print('corpus',json.dumps({'sha256':[digest(c) for c in (train,ev,anchor)],'raw_math_share':math_share}))
    results=[]
    for seed in SEEDS:
        torch.manual_seed(seed); a=ByteModel(16,2,1,False); h=ByteModel(16,2,1,True); h.load_state_dict(a.state_dict())
        rng=random.Random(seed); batches=[]
        for _ in range(8):
            rows=[]
            for domain in DOMAINS:
                for _ in range(1 if domain=='math' else 2):
                    r=rng.choice(train[domain]); j=rng.randrange(len(r)-24); rows.append(r[j:j+25])
            batches.append(torch.tensor([list(r) for r in rows],dtype=torch.long))
        receipt={'seed':seed,'scheduled_math_share':25/(11*25)}
        for label,m in (('attention',a),('hybrid',h)):
            before=bpb(m.eval(),anchor); m.train(); opt=torch.optim.AdamW(m.parameters(),lr=.003)
            t=time.perf_counter()
            for x in batches:
                opt.zero_grad(set_to_none=True); y,_=m(x[:,:-1],chunk_size=8)
                loss=F.cross_entropy(y.reshape(-1,256),x[:,1:].reshape(-1)); loss.backward(); opt.step(); assert torch.isfinite(loss)
            elapsed=time.perf_counter()-t; m.eval(); scores=bpb(m,ev); after=bpb(m,anchor)
            receipt[label]={'bpb':scores,'macro_bpb':statistics.mean(scores.values()),'synthetic_anchor_drift':statistics.mean(after[d]-before[d] for d in DOMAINS),'decode_ms_per_byte':latency(m,seed),'train_s':elapsed}
            assert all(math.isfinite(v) for v in scores.values()) and m.donor_forward_calls==0
        results.append(receipt); print('seed_result',json.dumps(receipt,sort_keys=True),flush=True)
    assert len(results)==5
    print('summary',json.dumps({k:{m:statistics.mean(r[k][m] for r in results) for m in ('macro_bpb','decode_ms_per_byte','train_s','synthetic_anchor_drift')} for k in ('attention','hybrid')}))
