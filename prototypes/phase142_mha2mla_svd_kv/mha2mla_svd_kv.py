"""Standalone Phase 142 reference, partial-RoPE MHA -> latent KV.
No production adapter; only PyTorch and the standard library.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn, Tensor
import torch.nn.functional as F


def _linear_rows(layer, x):
    # Fixed per-position GEMM shape: exact prefix invariance even for shorter inputs.
    return torch.stack([layer(row) for row in x.unbind(1)], dim=1)


def _rope(x, start, base):
    # x: B,T,H,R; adjacent even/odd pairs; absolute positions.
    r = x.shape[-1]
    if not r:
        return x
    freq = base ** (-torch.arange(0, r, 2, device=x.device, dtype=torch.float32) / r)
    angles = torch.arange(start, start+x.shape[1], device=x.device, dtype=torch.float32)[:, None] * freq
    c, s = angles.cos().to(x.dtype)[None, :, None, :], angles.sin().to(x.dtype)[None, :, None, :]
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a*c-b*s, a*s+b*c), -1).flatten(-2)


def _bytes(*xs):
    return sum(x.numel()*x.element_size() for x in xs)


@dataclass(frozen=True)
class MHAKVCache:
    k: Tensor
    v: Tensor

    @property
    def nbytes(self):
        return _bytes(self.k, self.v)

    @property
    def length(self):
        return self.k.shape[1]


@dataclass(frozen=True)
class MLAKVCache:
    c_kv: Tensor
    k_rope: Tensor

    @property
    def nbytes(self):
        return _bytes(self.c_kv, self.k_rope)

    @property
    def length(self):
        return self.c_kv.shape[1]


def _append(old, new):
    return new if old is None else torch.cat((old, new), dim=1)


def _validate(x, d):
    if x.ndim != 3 or x.shape[-1] != d or not x.shape[1]:
        raise ValueError('expected nonempty [batch,time,d_model]')


class MHAAttentionBlock(nn.Module):
    """Bias-free reference MHA, with the last rope_dim channels rotary per head."""
    def __init__(self, d_model, n_heads, rope_dim, rope_base=10000.0):
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
            raise ValueError('invalid head geometry')
        self.d_model, self.n_heads = d_model, n_heads
        self.head_dim = d_model // n_heads
        if rope_dim < 0 or rope_dim % 2 or rope_dim >= self.head_dim:
            raise ValueError('rope_dim must be even and smaller than head_dim')
        self.rope_dim, self.rope_base = rope_dim, rope_base
        self.content_dim = self.head_dim - rope_dim
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = [nn.Linear(d_model,d_model,bias=False) for _ in range(4)]

    def forward(self, x, cache=None, *, use_cache=False):
        _validate(x, self.d_model)
        if cache is not None and (not isinstance(cache,MHAKVCache) or not use_cache):
            raise ValueError('MHA cache requires use_cache=True')
        start = 0 if cache is None else cache.length
        b,t,_ = x.shape
        q,k,v = [_linear_rows(p,x).reshape(b,t,self.n_heads,self.head_dim) for p in (self.q_proj,self.k_proj,self.v_proj)]
        c = self.content_dim
        q = torch.cat((q[...,:c], _rope(q[...,c:],start,self.rope_base)), -1)
        k = torch.cat((k[...,:c], _rope(k[...,c:],start,self.rope_base)), -1)
        k,v = _append(None if cache is None else cache.k,k), _append(None if cache is None else cache.v,v)
        out=[]
        for i in range(t):
            end=start+i+1
            score=torch.einsum('bhd,bshd->bhs',q[:,i],k[:,:end])/math.sqrt(self.head_dim)
            out.append(torch.einsum('bhs,bshd->bhd',score.softmax(-1),v[:,:end]).reshape(b,-1))
        y=_linear_rows(self.o_proj,torch.stack(out,1))
        return (y,MHAKVCache(k,v)) if use_cache else y


class MLAAttentionBlock(nn.Module):
    """Latent-space attention; no reconstructed full K/V cache, even transiently.

    Whole-sequence forward supports autograd. The reference uses per-position
    causal reductions instead of a fused kernel to enforce strict prefix parity.
    """
    def __init__(self,d_model,n_heads,kv_latent_dim,rope_dim,rope_base=10000.0):
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
            raise ValueError('invalid head geometry')
        self.d_model,self.n_heads=d_model,n_heads
        self.head_dim=d_model//n_heads
        if rope_dim<0 or rope_dim%2 or rope_dim>=self.head_dim or not 0<kv_latent_dim<=d_model:
            raise ValueError('invalid latent or rotary dimension')
        self.rope_dim,self.rope_base=rope_dim,rope_base
        self.kv_latent_dim=kv_latent_dim
        self.content_dim=self.head_dim-rope_dim
        self.q_proj=nn.Linear(d_model,d_model,bias=False)
        self.w_dkv=nn.Linear(d_model,kv_latent_dim,bias=False)
        self.w_uk=nn.Linear(kv_latent_dim,n_heads*self.content_dim,bias=False)
        self.w_uv=nn.Linear(kv_latent_dim,d_model,bias=False)
        self.k_rope_proj=nn.Linear(d_model,n_heads*rope_dim,bias=False) if rope_dim else None
        self.o_proj=nn.Linear(d_model,d_model,bias=False)

    def forward(self,x,cache=None,*,use_cache=False):
        _validate(x,self.d_model)
        if cache is not None and (not isinstance(cache,MLAKVCache) or not use_cache):
            raise ValueError('MLA cache requires use_cache=True')
        start=0 if cache is None else cache.length
        b,t,_=x.shape
        h,c,r,l=self.n_heads,self.content_dim,self.rope_dim,self.kv_latent_dim
        q=_linear_rows(self.q_proj,x).reshape(b,t,h,self.head_dim)
        latent=_linear_rows(self.w_dkv,x)
        kr=(_rope(_linear_rows(self.k_rope_proj,x).reshape(b,t,h,r),start,self.rope_base)
            if r else x.new_empty(b,t,h,0))
        qr=_rope(q[...,c:],start,self.rope_base)
        latent,kr=_append(None if cache is None else cache.c_kv,latent),_append(None if cache is None else cache.k_rope,kr)
        uk=self.w_uk.weight.reshape(h,c,l)
        uv=self.w_uv.weight.reshape(h,self.head_dim,l)
        out=[]
        for i in range(t):
            end=start+i+1
            # q^T U_K c; rotary branch is preserved independently.
            qlat=torch.einsum('bhc,hcl->bhl',q[:,i,:,:c],uk)
            scores=torch.einsum('bhl,bsl->bhs',qlat,latent[:,:end])
            if r:
                scores=scores+torch.einsum('bhr,bshr->bhs',qr[:,i],kr[:,:end])
            weights=(scores/math.sqrt(self.head_dim)).softmax(-1)
            pooled=torch.einsum('bhs,bsl->bhl',weights,latent[:,:end])
            out.append(torch.einsum('bhl,hdl->bhd',pooled,uv).reshape(b,-1))
        y=_linear_rows(self.o_proj,torch.stack(out,1))
        return (y,MLAKVCache(latent,kr)) if use_cache else y


def _new_mla(mha,rank):
    if not isinstance(mha,MHAAttentionBlock):
        raise TypeError('adapter requires the explicit partial-RoPE reference MHA contract')
    return MLAAttentionBlock(mha.d_model,mha.n_heads,rank,mha.rope_dim,mha.rope_base).to(mha.q_proj.weight)


@torch.no_grad()
def convert_mha_to_mla_svd(mha_layer,kv_latent_dim):
    """Joint truncated SVD of [nonrotary K; V]; source weights never changed.

    D = sqrt(S) Vh, U = U_svd sqrt(S). Rotary K rows, Q and O are copied.
    Full-RoPE checkpoints need an explicit architecture migration, not this adapter.
    """
    m=mha_layer
    out=_new_mla(m,kv_latent_dim)
    h,c,r=m.n_heads,m.content_dim,m.rope_dim
    k=m.k_proj.weight.reshape(h,m.head_dim,m.d_model)
    joint=torch.cat((k[:,:c].reshape(h*c,m.d_model),m.v_proj.weight),0)
    work=joint if joint.dtype==torch.float64 else joint.float()
    u,s,vh=torch.linalg.svd(work,full_matrices=False)
    root=s[:kv_latent_dim].sqrt()
    down=root[:,None]*vh[:kv_latent_dim]
    up=u[:,:kv_latent_dim]*root[None,:]
    out.w_dkv.weight.copy_(down)
    out.w_uk.weight.copy_(up[:h*c]); out.w_uv.weight.copy_(up[h*c:])
    if r:
        out.k_rope_proj.weight.copy_(k[:,c:].reshape(h*r,m.d_model))
    out.q_proj.weight.copy_(m.q_proj.weight); out.o_proj.weight.copy_(m.o_proj.weight)
    return out.train(m.training)


@torch.no_grad()
def random_mla_control(mha,kv_latent_dim):
    """Same geometry and copied Q/O/rotary weights; randomize ONLY low-rank factors."""
    out=_new_mla(mha,kv_latent_dim)
    out.q_proj.weight.copy_(mha.q_proj.weight); out.o_proj.weight.copy_(mha.o_proj.weight)
    if mha.rope_dim:
        out.k_rope_proj.weight.copy_(mha.k_proj.weight.reshape(mha.n_heads,mha.head_dim,mha.d_model)[:,mha.content_dim:].reshape(-1,mha.d_model))
    return out.train(mha.training)


def select_attention(mha,mla=None,*,enabled=False):
    """Flag-off returns the original object; never executes or converts MLA."""
    if not enabled:
        return mha
    if mla is None:
        raise ValueError('enabled MLA must be explicitly supplied')
    return mla


@torch.no_grad()
def pack_int8(module):
    """Prototype symmetric per-tensor snapshot; no production format claim."""
    packed={}
    for name,w in module.state_dict().items():
        if not w.is_floating_point() or not torch.isfinite(w).all():
            raise ValueError('expected finite floating weights')
        scale=(w.detach().float().abs().max()/127).clamp_min(torch.finfo(torch.float32).tiny).cpu()
        q=(w.detach().float().cpu()/scale).round().clamp(-127,127).to(torch.int8)
        packed[name]={'q':q.contiguous(),'scale':scale}
    return packed


@torch.no_grad()
def restore_int8(module,packed):
    state=module.state_dict()
    if state.keys()!=packed.keys():
        raise ValueError('snapshot keys do not match')
    restored={}
    for name,w in state.items():
        q,s=packed[name]['q'],packed[name]['scale']
        if q.dtype!=torch.int8 or q.shape!=w.shape or s.dtype!=torch.float32 or s.ndim!=0 or not torch.isfinite(s) or s<=0:
            raise ValueError('invalid quantized tensor')
        restored[name]=(q.float()*s).to(w)
    module.load_state_dict(restored,strict=True)
    return module
