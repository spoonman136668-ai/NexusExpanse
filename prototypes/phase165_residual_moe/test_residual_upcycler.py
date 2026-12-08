"""Reduced native-interface fixtures; not actual Phase 71 checkpoint evidence."""
from copy import deepcopy
import random
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from residual_upcycler import ResidualCore,Session,verify_zero_shock,budget,STRUCTURAL

@pytest.fixture(scope='module',autouse=True)
def one_thread():
    old=torch.get_num_threads();torch.set_num_threads(1);yield;torch.set_num_threads(old)

class FFN(nn.Module):
    def __init__(self,d):
        super().__init__();self.fc1=nn.Linear(d,2*d);self.fc2=nn.Linear(2*d,d);self.gate_proj=nn.Linear(d,1)
        self.enable_skip=True;self.register_buffer('tau_eval',torch.tensor(float('-inf')))
    def gate_scores(self,x):return self.gate_proj(x.detach()).squeeze(-1)
    def forward(self,h,valid_length):
        scores=self.gate_scores(h);deep=scores>=self.tau_eval if self.enable_skip else torch.ones_like(scores,dtype=torch.bool)
        deep[:,valid_length:]=False
        out=torch.zeros_like(h);out[deep]=self.fc2(F.silu(self.fc1(h[deep]))).to(out.dtype)
        return out,scores,deep

class Layer(nn.Module):
    def __init__(self,d,h):
        super().__init__();self.attn_norm=nn.LayerNorm(d);self.ffn_norm=nn.LayerNorm(d);self.attn=nn.MultiheadAttention(d,h,batch_first=True)
        self.ffn=FFN(d);self.ffn_drop=nn.Identity()
    def attention_residual(self,x,mask):
        return x+self.attn(self.attn_norm(x),self.attn_norm(x),self.attn_norm(x),attn_mask=mask,need_weights=False)[0]
    def forward(self,x,mask,out_norm,emb,targets,valid_length):
        y=self.attention_residual(x,mask);return y+self.ffn(self.ffn_norm(y),valid_length)[0],y.new_zeros(()),0.

class Parent(nn.Module):
    def __init__(self,**kw):
        super().__init__();self.dim=kw.get('dim',16);self.lower_dim=kw.get('lower_dim',12);self.lower_heads=kw.get('lower_heads',3);self.boundary_upper_start=4;self.boundary_mode='structural';self.boundary_stride_cap=kw.get('boundary_stride_cap',4);self.max_seq_len=kw.get('max_seq_len',16);self.use_sdpa=False;self.fixed_eval_geometry=False
        d=self.lower_dim;u=self.dim
        self.emb=nn.Embedding(256,d);self.pos_emb=nn.Embedding(self.max_seq_len,d);self.layers=nn.ModuleList([Layer(d,self.lower_heads) for _ in range(4)]+[Layer(u,kw.get('n_heads',4)) for _ in range(12)])
        self.boundary_up_proj=nn.Linear(d,u,bias=False);self.boundary_down_proj=nn.Linear(u,d,bias=False);self.boundary_gate=nn.Parameter(torch.tensor(.5));self.out_norm=nn.LayerNorm(d);self.readout=nn.Linear(d,256,bias=False) if kw.get('untied_readout',True) else None;self.drop=nn.Identity()
    @property
    def readout_weight(self):return self.emb.weight if self.readout is None else self.readout.weight
    def new_kv_cache(self):return NativeReference(self)

class NativeReference:
    """Independent physical lower / compact upper cache, native scalar operations."""
    def __init__(self,m):
        self.m=m;self.pos=0;self.last=0;self.positions=[];self.carry=None
        self.kv=[(torch.empty(1,l.attn.num_heads,m.max_seq_len if i<4 else 0,l.attn.head_dim),torch.empty(1,l.attn.num_heads,m.max_seq_len if i<4 else 0,l.attn.head_dim)) for i,l in enumerate(m.layers)]
    def layer(self,i,x,slot):
        l=self.m.layers[i];a=l.attn;packed=F.linear(l.attn_norm(x),a.in_proj_weight,a.in_proj_bias)
        q,k,v=packed.unflatten(-1,(3,a.num_heads,-1)).unsqueeze(3).unbind(1)
        ks,vs=self.kv[i]
        if i<4:
            ks[:,:,slot:slot+1].copy_(k);vs[:,:,slot:slot+1].copy_(v);n=min(self.pos+1,self.m.max_seq_len);ks,vs=ks[:,:,:n],vs[:,:,:n]
        else:
            ks=torch.cat((ks,k),2);vs=torch.cat((vs,v),2);self.kv[i]=(ks,vs)
        x=x+a.out_proj(F.scaled_dot_product_attention(q,ks,vs).reshape(1,-1));n=l.ffn_norm(x);f=l.ffn
        if not f.enable_skip or bool((f.gate_scores(n)>=f.tau_eval).item()):x=x+f.fc2(F.silu(f.fc1(n)))
        return x
    @torch.inference_mode()
    def append(self,b):
        m=self.m;p=self.pos;slot=p%m.max_seq_len
        if self.positions and p-self.positions[0]>=m.max_seq_len:
            self.positions.pop(0)
            for i in range(4,16):self.kv[i]=tuple(x[:,:,1:].clone() for x in self.kv[i])
        x=(m.emb.weight[b]+m.pos_emb.weight[slot])[None]
        for i in range(4):x=self.layer(i,x,slot)
        if p==0 or b in STRUCTURAL or p-self.last==m.boundary_stride_cap:
            y=m.boundary_up_proj(x)
            for i in range(4,16):y=self.layer(i,y,slot)
            self.carry=m.boundary_down_proj(y);self.last=p;self.positions.append(p)
        self.pos+=1
        return F.linear(m.out_norm(x+m.boundary_gate.tanh()*self.carry),m.readout_weight)[0]

@pytest.mark.parametrize('jitter',[0.,1e-3])
@pytest.mark.parametrize('untied',[True,False])
def test_exact_zero_shock_wrap_and_custody(jitter,untied):
    torch.manual_seed(165);p=Parent(untied_readout=untied).eval();p.layers[4].ffn.tau_eval.fill_(100.)
    before={k:v.clone() for k,v in p.state_dict().items()};m=ResidualCore(p,full=False,router_jitter=jitter).eval()
    assert all(torch.equal(v,m.base.state_dict()[k]) for k,v in before.items())
    assert verify_zero_shock(p,m,[b'abc\x00.\xff',b'.'*35,b'abcdefgh'*5])==0.
    assert all(torch.equal(v,p.state_dict()[k]) for k,v in before.items())
    assert all(not torch.count_nonzero(e.down.weight) for r in m.moe for e in r.experts)

@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_prefix100(dtype):
    torch.manual_seed(166);m=ResidualCore(Parent(),full=False).eval()
    # Nonzero motif and expert output exercise the real causal path.
    with torch.no_grad():
        m.motif.kernel.normal_(std=.01)
        for r in m.moe:
            for e in r.experts:e.down.weight.normal_(std=.01)
    rng=random.Random(166)
    for i in range(100):
        p=bytes(rng.randrange(256) for _ in range(1+i%5));s=bytes(rng.randrange(256) for _ in range(3))
        assert torch.equal(Session(m,kv_dtype=dtype).prefill(p),Session(m,kv_dtype=dtype).prefill(p+s)[:len(p)])

def test_checkpoint_gradient_equivalence():
    torch.manual_seed(165);a=ResidualCore(Parent(),full=False,router_jitter=.001).train();b=deepcopy(a);b.grad_checkpoint=True
    ids=torch.tensor([list(b'a.b.c.d.'),list(b'abcdefgh')]);labels=(ids+1)%256
    x,counts=a.loss(ids,labels);y,other=b.loss(ids,labels);assert torch.equal(x,y) and torch.equal(counts,other)
    x.backward();y.backward()
    for (na,pa),(nb,pb) in zip(a.named_parameters(),b.named_parameters(),strict=True):
        assert na==nb
        assert (pa.grad is None)==(pb.grad is None),na
        if pa.grad is not None:assert torch.equal(pa.grad,pb.grad),na
    assert a.motif.kernel.grad.abs().max()>0
    assert any(e.down.weight.grad is not None and e.down.weight.grad.abs().max()>0 for r in a.moe for e in r.experts)

def test_budget_and_fail_closed():
    m=ResidualCore(Parent(),full=False).train()
    assert sum(p.numel() for p in m.parameters())>sum(p.numel() for p in m.base.parameters())
    assert budget(324383233,384)['total_mib']<budget(324383233,1024)['total_mib']
    with pytest.raises(ValueError):ResidualCore(Parent())
    with pytest.raises(ValueError):m(torch.tensor([[256]]))
    with pytest.raises(ValueError):m(torch.zeros(1,17,dtype=torch.long))
    with pytest.raises(ValueError):Session(m)
    with pytest.raises(ValueError):ResidualCore(Parent(),full=False,router_jitter=float('nan'))

def test_optimizer_hook_and_router_stats():
    m=ResidualCore(Parent(),full=False,router_jitter=.001).train();m.grad_checkpoint=True
    ids=torch.full((2,8),ord('.'),dtype=torch.long);opt=m.optimizer(lr=.001,factory=partial_sgd)
    loss,counts=m.loss(ids,(ids+1)%256);assert counts.shape==(12,8) and (counts.sum(1)==32).all()
    opt.zero_grad();loss.backward();opt.step();assert torch.isfinite(loss)

def partial_sgd(params,*,lr):return torch.optim.SGD(params,lr=lr)
