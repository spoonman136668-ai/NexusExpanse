import copy
import io
import json
import math
import pytest
import torch
from torch import nn
import torch.nn.functional as F
from mha2mla_svd_kv import (MHAAttentionBlock, MLAAttentionBlock, MLAKVCache,
    convert_mha_to_mla_svd, random_mla_control, select_attention, pack_int8, restore_int8)


@pytest.fixture(autouse=True, scope='module')
def single_thread():
    prior=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prior)


def make(seed=11):
    torch.manual_seed(seed)
    return MHAAttentionBlock(32,2,2).eval()


@torch.no_grad()
def test_cache_and_rope():
    m=make(); a=convert_mha_to_mla_svd(m,12)
    x=torch.randn(2,19,32)
    _,mc=m(x,use_cache=True); _,ac=a(x,use_cache=True)
    assert isinstance(ac,MLAKVCache)
    assert set(vars(ac))=={'c_kv','k_rope'}
    assert mc.nbytes==2*19*64*4 and ac.nbytes==2*19*16*4
    assert mc.nbytes/ac.nbytes>=4
    assert torch.equal(mc.k[..., -2:],ac.k_rope)
    # Full-rank conversion should reproduce MHA apart from floating arithmetic.
    full=convert_mha_to_mla_svd(m,32)
    torch.testing.assert_close(full(x),m(x),atol=1e-5,rtol=0)


@torch.no_grad()
def test_joint_svd_optimal_and_source_unchanged():
    m=make(); old=copy.deepcopy(m.state_dict()); a=convert_mha_to_mla_svd(m,12)
    j=torch.cat((m.k_proj.weight.reshape(2,16,32)[:,:14].reshape(28,32),m.v_proj.weight))
    approx=torch.cat((a.w_uk.weight,a.w_uv.weight))@a.w_dkv.weight
    tail=torch.linalg.svdvals(j)[12:].square().sum()
    torch.testing.assert_close((j-approx).square().sum(),tail,atol=1e-5,rtol=1e-5)
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in old.items())
    assert torch.equal(a.q_proj.weight,m.q_proj.weight)
    assert torch.equal(a.o_proj.weight,m.o_proj.weight)


@torch.no_grad()
def test_100_prefix_probes():
    a=convert_mha_to_mla_svd(make(),12)
    g=torch.Generator().manual_seed(901)
    for i in range(100):
        t=4+i%14; cut=1+i%(t-1)
        x=torch.randn(2,t,32,generator=g); changed=x.clone()
        changed[:,cut:]=torch.randn(2,t-cut,32,generator=g)
        ref=a(x)[:,:cut]
        assert torch.equal(ref,a(changed)[:,:cut]),i
        assert torch.equal(ref,a(x[:,:cut])),i


@pytest.mark.parametrize('seed',[11,23,37,41,53])
@torch.no_grad()
def test_streaming(seed):
    a=convert_mha_to_mla_svd(make(seed),12)
    x=torch.randn(2,21,32); whole,cache=a(x,use_cache=True)
    for chunks in ([1]*21,[4,6,1,10]):
        start=0; c=None; outputs=[]
        for size in chunks:
            y,c=a(x[:,start:start+size],c,use_cache=True); outputs.append(y); start+=size
            assert c.length==start and c.nbytes==2*start*16*4
        torch.testing.assert_close(torch.cat(outputs,1),whole,atol=1e-5,rtol=0)
        assert torch.equal(c.c_kv,cache.c_kv) and torch.equal(c.k_rope,cache.k_rope)
    assert torch.equal(a(x),whole)


@torch.no_grad()
def test_flag_off_and_int8():
    m=make(); a=convert_mha_to_mla_svd(m,12); x=torch.randn(1,10,32)
    assert select_attention(m,a,enabled=False) is m
    assert torch.equal(select_attention(m,a)(x),m(x))
    assert select_attention(m,a,enabled=True) is a
    for obj in (m,a):
        p=pack_int8(obj); f=io.BytesIO(); torch.save(p,f); f.seek(0)
        saved=torch.load(f,weights_only=True)
        clone=restore_int8(copy.deepcopy(obj),saved); repack=pack_int8(clone)
        other=restore_int8(copy.deepcopy(obj),p)
        for name in p:
            for field in ('q','scale'):
                assert torch.equal(saved[name][field],p[name][field])
                assert torch.equal(repack[name][field],p[name][field])
        assert torch.equal(clone(x),other(x))


def test_invalid_geometry_and_cache():
    m=make(); a=convert_mha_to_mla_svd(m,12); x=torch.randn(1,3,32)
    with pytest.raises(ValueError): MLAAttentionBlock(32,2,12,3)
    with pytest.raises(ValueError): convert_mha_to_mla_svd(m,33)
    with pytest.raises(TypeError): convert_mha_to_mla_svd(nn.MultiheadAttention(32,2),12)
    with pytest.raises(ValueError): select_attention(m,enabled=True)
    _,c=m(x,use_cache=True)
    with pytest.raises(ValueError): a(x,c,use_cache=True)
    _,c=a(x,use_cache=True)
    with pytest.raises(ValueError): a(x,c)


class ByteLM(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(256,32); self.att=MHAAttentionBlock(32,2,2); self.head=nn.Linear(32,256)
    def forward(self,x):
        h=self.emb(x); return self.head(h+self.att(h))


ALPHABETS=[b'abcdefghijklmnopqrstuvwxyz ',b'ABCDEFGHIJKLMNOPQRSTUVWXYZ ',b'.,!?;: abcdef',b'()[] abcdef',b'aeiou rstln',b'abcdefghijklm ']


def batches(seed,n):
    g=torch.Generator().manual_seed(seed); result=[]
    for i in range(n):
        a=torch.tensor(list(ALPHABETS[i%6])); starts=torch.randint(len(a),(4,1),generator=g)
        stride=torch.randint(1,4,(4,1),generator=g)
        seq=a[(starts+stride*torch.arange(17)[None,:])%len(a)]
        result.append((seq[:,:-1],seq[:,1:]))
    return result


def loss(model,batch):
    x,y=batch; return F.cross_entropy(model(x).flatten(0,1),y.flatten())


@torch.no_grad()
def bpb(model,data):
    return sum(loss(model,b).item() for b in data)/len(data)/math.log(2)


def train_step(model,opt,b,healing=False):
    opt.zero_grad(set_to_none=True); loss(model,b).backward()
    if healing and isinstance(model.att,MHAAttentionBlock):
        model.att.k_proj.weight.grad.reshape(2,16,32)[:,14:].zero_()
    opt.step()


@pytest.mark.parametrize('seed',[11,23,37,41,53])
def test_five_seed_healing(seed):
    torch.manual_seed(seed); base=ByteLM()
    opt=torch.optim.AdamW(base.parameters(),lr=.003,weight_decay=0)
    for b in batches(seed+1000,48): train_step(base,opt,b)
    source=copy.deepcopy(base.state_dict()); held=batches(seed+3000,12); heal=batches(seed+2000,24)
    arms={'MHA':copy.deepcopy(base),'SVD':copy.deepcopy(base),'random':copy.deepcopy(base)}
    arms['SVD'].att=convert_mha_to_mla_svd(base.att,12)
    arms['random'].att=random_mla_control(base.att,12)
    target=bpb(base,held)+.01; results={}
    for name,model in arms.items():
        model.requires_grad_(False)
        layers=(model.att.k_proj,model.att.v_proj) if name=='MHA' else (model.att.w_dkv,model.att.w_uk,model.att.w_uv)
        for layer in layers: layer.requires_grad_(True)
        opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.003,weight_decay=0)
        initial=bpb(model,held); curve={0:initial}; first=0 if initial<=target else None
        for step,b in enumerate(heal,1):
            train_step(model,opt,b,healing=True)
            if step%8==0:
                curve[step]=bpb(model,held)
                if first is None and curve[step]<=target: first=step
        assert all(math.isfinite(v) for v in curve.values())
        results[name]={'bpb':curve,'first_measured_step_to_target':first}
        if name!='MHA':
            with torch.no_grad():
                _,c=model.att(model.emb(held[0][0]),use_cache=True)
                _,m=base.att(base.emb(held[0][0]),use_cache=True)
            assert m.nbytes/c.nbytes==4
    assert all(torch.equal(v,base.state_dict()[k]) for k,v in source.items())
    print('PHASE142',json.dumps({'seed':seed,'target':target,'arms':results},sort_keys=True))


@torch.no_grad()
@pytest.mark.parametrize('rank,expected',[(128,8.0),(256,16/3)])
def test_requested_width_cache_bytes(rank,expected):
    torch.manual_seed(142)
    m=MHAAttentionBlock(1024,16,8).eval()
    a=convert_mha_to_mla_svd(m,rank)
    x=torch.randn(1,3,1024)
    _,mc=m(x,use_cache=True); _,ac=a(x,use_cache=True)
    assert mc.nbytes==3*2048*4
    assert ac.nbytes==3*(rank+128)*4
    assert mc.nbytes/ac.nbytes==expected
    assert torch.equal(mc.k[..., -8:],ac.k_rope)
