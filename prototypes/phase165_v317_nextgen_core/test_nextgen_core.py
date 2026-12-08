import hashlib,random,gc
from dataclasses import replace
import pytest
import torch
from nextgen_core import Config,Core,Session,StaticKV,budget,CUT
from radix_adapter import RadixAdapter
from snapshot import save,load

@pytest.fixture(scope='session',autouse=True)
def deterministic():
    torch.set_num_threads(1);torch.manual_seed(165);torch.use_deterministic_algorithms(True)

def small(**kwargs):
    return replace(Config(lower_dim=16,lower_heads=2,upper_dim=24,upper_heads=3,lower_hidden=32,expert_hidden=30,context=128,stride_cap=7),**kwargs)

def model(c=None,*,learned_motif=True,seed=165):
    torch.manual_seed(seed);m=Core(c or small()).eval()
    if learned_motif:
        with torch.no_grad():m.motif.kernel.normal_(0,.05)
    return m

def exact(a,b):
    assert a.shape==b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    assert torch.equal(a,b),f'max diff {(a-b).abs().max().item()}'

def exact_session(a,b):
    assert a.position==b.position and a.last_boundary==b.last_boundary and list(a.history)==list(b.history)
    exact(a.carry,b.carry)
    for x,y in zip(a.kv,b.kv,strict=True):
        assert list(x.positions)==list(y.positions)
        for u,v in zip(x.view(),y.view(),strict=True):exact(u,v)

def test_prefix100():
    m=model(small(context=13,stride_cap=4));rng=random.Random(165)
    for i in range(100):
        n=rng.randint(1,17);prefix=bytes(rng.randrange(256) for _ in range(n));suffix=bytes(rng.randrange(256) for _ in range(rng.randint(1,5)))
        a,b=Session(m),Session(m);short=a.prefill(prefix);long=b.prefill(prefix+suffix)
        exact(short,long[:n]);c=Session(m);exact(short,c.prefill(prefix+bytes(x^255 for x in suffix))[:n])

@pytest.mark.parametrize('raw',[b' '*45,b'abcxyz0123456789'*3,bytes(range(50)),b'\x00\xff \n'*15])
def test_ring_wrap(raw):
    m=model(small(context=11,stride_cap=4));a,b=Session(m),Session(m,static=False)
    pointers=[(x.k.data_ptr(),x.v.data_ptr()) for x in a.kv]
    for byte in raw:
        x,y=a.step(byte),b.step(byte);exact(x,y);assert x.argmax()==y.argmax();exact_session(a,b)
        for ar,br in zip(a.last_routes,b.last_routes,strict=True):assert torch.equal(ar,br)
    assert pointers==[(x.k.data_ptr(),x.v.data_ptr()) for x in a.kv]
    assert all(x.k.dtype==torch.bfloat16 for x in a.kv)

def test_static_no_cat(monkeypatch):
    m=model(small(context=8,stride_cap=3));a=Session(m)
    def bad(*args,**kwargs):raise AssertionError('torch.cat during static decode')
    monkeypatch.setattr(torch,'cat',bad);a.prefill(b' '*25)

def test_zero_shock_and_kernel_gradient():
    m=model(learned_motif=False);raw=b'a \xffb\x00cde'
    exact(Session(m).prefill(raw),Session(m,motif=False).prefill(raw))
    ids=torch.tensor([list(raw)]);m.train();a,_,_=m(ids);b,_,_=m(ids,motif=False);exact(a,b)
    a.square().mean().backward();assert m.motif.kernel.grad.abs().sum()>0

@pytest.mark.parametrize('block',[64,128])
def test_native_radix(block):
    m=model(small(context=160));a=RadixAdapter(m,tenant='test',block_size=block,max_bytes=8*1024**2)
    p=(b'abcdefghijklmno'*10)[:block];r=p+b'\xff z';x,s,u=a.prefill(p);assert u==0
    for prompt,expected in [(p,block-1),(r,block),(r+b'\x00',block)]:
        logits,restored,reused=a.prefill(prompt);fresh=Session(m);y=fresh.prefill(prompt)[-1]
        assert reused==expected;exact(logits,y);exact_session(restored,fresh)
        for byte in b'\x00\xff x':exact(restored.step(byte),fresh.step(byte))
    assert a.cache.resident_bytes<=a.cache.max_bytes
    long=b'!'*161;logits,s,u=a.prefill(long);assert u==0;exact(logits,Session(m).prefill(long)[-1])

def test_radix_negative_and_eviction():
    m=model();a=RadixAdapter(m,tenant='A',max_bytes=1);p=b'a'*64
    a.prefill(p);_,_,u=a.prefill(p);assert u==0 and a.cache.resident_bytes==0
    b=RadixAdapter(m,tenant='B');assert a.namespace!=b.namespace
    with torch.no_grad():m.gate.add_(1)
    with pytest.raises(RuntimeError):a.prefill(p)

def filehash(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def test_snapshot(tmp_path):
    m=model();p=tmp_path/'a.int8';r=tmp_path/'b.int8';save(m,p,quantize_reference=True)
    restored=load(p,expected_config=m.c);save(restored,r);assert filehash(p)==filehash(r)
    raw=b'raw\x00\xff text '+b' '*135;a,b=Session(m),Session(restored)
    exact(a.prefill(raw),b.prefill(raw));exact_session(a,b)
    for x in b'next':exact(a.step(x),b.step(x))
    with pytest.raises(ValueError):load(p,expected_config=small(context=32))
    data=bytearray(p.read_bytes());data[-5]^=1;p.write_bytes(data)
    with pytest.raises(ValueError):load(p,expected_config=m.c)

@pytest.mark.parametrize('c',[small(),Config()])
def test_budget_actual_geometry(c):
    with torch.device('meta'):m=Core(c)
    total=sum(p.numel() for p in m.parameters());active=total-sum(p.numel() for l in m.layers[CUT:] for e in l.ffn.experts[c.top_k:] for p in e.parameters())
    b=budget(c,seq=min(c.context,384));assert total==b['total_params'] and active==b['active_params_boundary']
    if c==Config():
        assert 300e6<=total<=400e6 and 120e6<=active<=140e6 and b['estimated_training_mib']<10240
        assert sum(StaticKV(l,c,'meta').nbytes for l in m.layers)==b['static_bf16_kv_bytes']
        assert m.motif.kernel.numel()+m.motif.mix.numel()==15360
    else:
        s=Session(model(c));assert sum(x.nbytes for x in s.kv)==b['static_bf16_kv_bytes']

def test_sparse_router_training_and_ties():
    m=model();moe=m.layers[4].ffn
    with torch.no_grad():moe.router.weight.zero_()
    calls=[];hooks=[e.register_forward_hook(lambda mod,inp,out,i=i:calls.append(i)) for i,e in enumerate(moe.experts)]
    x=torch.randn(3,m.c.upper_dim,requires_grad=True);out,b,z,idx=moe(x)
    assert calls==[0,1] and idx.tolist()==[[0,1]]*3;assert b.item()==1.;assert z.item()>0
    (out.square().mean()+.01*b+.001*z).backward();assert moe.router.weight.grad is not None
    assert all(p.grad is None for e in moe.experts[2:] for p in e.parameters())
    for h in hooks:h.remove()
    m.train();ids=torch.tensor([list(b'abc de!'),list(b'xyz 123')]);target=(ids+1)%256
    loss=m.loss(ids,target);assert torch.isfinite(loss);loss.backward()
    assert all(l.ffn.router.weight.grad is not None for l in m.layers[4:]);assert m.motif.kernel.grad is not None

@pytest.mark.parametrize('bad',[-1,256,True,'a'])
def test_invalid_byte(bad):
    with pytest.raises(ValueError):Session(model()).step(bad)

def test_full_size_snapshot_and_replay(tmp_path):
    c=Config();m=model(c);assert sum(p.numel() for p in m.parameters())==324383233
    # Full-size zero-shock and 100 separately constructed prefix probes.
    with torch.no_grad():
        kernel=m.motif.kernel.clone();m.motif.kernel.zero_()
    exact(Session(m).prefill(b'ab '),Session(m,motif=False).prefill(b'ab '))
    with torch.no_grad():m.motif.kernel.copy_(kernel)
    rng=random.Random(165)
    for i in range(100):
        prefix=bytes([rng.randrange(256)])
        suffix=bytes([rng.randrange(256)])
        exact(Session(m).prefill(prefix),Session(m).prefill(prefix+suffix)[:1])
    # Full-width native radix, including exact hit, carry and next decode.
    adapter=RadixAdapter(m,tenant='full-width',max_bytes=16*1024**2)
    prompt=b'a'*64;original,_,u=adapter.prefill(prompt);assert u==0
    cached,s,u=adapter.prefill(prompt);assert u==63;exact(original,cached)
    fresh=Session(m);exact(original,fresh.prefill(prompt)[-1]);exact_session(s,fresh)
    exact(s.step(32),fresh.step(32));del adapter,s,fresh
    raw=b'\x00 a\xff';p=tmp_path/'full.int8';r=tmp_path/'repack.int8';save(m,p,quantize_reference=True)
    a,b=Session(m),Session(m,static=False);x=a.prefill(raw);exact(x,b.prefill(raw));exact_session(a,b)
    assert sum(k.nbytes for k in a.kv)==budget()['static_bf16_kv_bytes']
    next_logits=a.step(0);del a,b,m;gc.collect()
    restored=load(p,expected_config=c);save(restored,r);assert filehash(p)==filehash(r)
    s=Session(restored);exact(x,s.prefill(raw));exact(next_logits,s.step(0))


def test_full_width_ring_wrap():
    # Full production widths and all experts, shortened context isolates wrap.
    c=replace(Config(),context=8,stride_cap=4);m=model(c);a,b=Session(m),Session(m,static=False)
    ptr=[(x.k.data_ptr(),x.v.data_ptr()) for x in a.kv]
    for byte in b' '*19+b'abcdefghi':
        x,y=a.step(byte),b.step(byte);exact(x,y);assert x.argmax()==y.argmax();exact_session(a,b)
    assert all(x.start!=0 for x in a.kv[4:]);assert ptr==[(x.k.data_ptr(),x.v.data_ptr()) for x in a.kv]


def test_gpt_init_scale_and_balanced_router():
    m=model(small(),learned_motif=False).train()
    ids=torch.randint(0,256,(2,64),dtype=torch.long)
    targets=torch.randint(0,256,(2,64),dtype=torch.long)
    loss=m.loss(ids,targets,balance_coeff=0.05,z_coeff=0.001)
    assert 4.5<loss.item()<6.8,f'unexpected initial CE+aux loss {loss.item()}'
    assert m.motif.kernel.abs().max().item()==0.0
