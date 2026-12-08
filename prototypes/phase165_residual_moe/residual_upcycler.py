"""DEV-only native Phase 71 neural transplant; no donor, tokenizer or runtime memory migration.

Native inputs and scalar FP32 stream geometry are retained. The BF16 mirrored
ring is an explicitly separate precision mode, never used to claim FP32 parity.
"""
from collections import deque
from copy import deepcopy
from functools import partial
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

SOURCE_SHA = 'f2be574d721b4e677d3d2fe2eeaa585c3e0ef032'
PROTOTYPE_SHA = '86712dc20e22fd0ca21007e8245ec713696e0b2b'
STRUCTURAL = frozenset(b' \n\t\r.,;:()[]{}=+-*/<>')
SCHEMA = 'nexus.phase165.shared-residual.neural.v1'
CUT, LAYERS, EXPERTS, TOP_K = 4, 16, 8, 2

class Motif(nn.Module):
    """Exact Phase 165 four-branch causal motif parameterization."""
    def __init__(self, d):
        super().__init__()
        self.kernel = nn.Parameter(torch.zeros(d, 4, 4))
        self.mix = nn.Parameter(torch.full((d, 4), .25))

    def forward(self, windows):
        z = (windows.transpose(-1, -2).unsqueeze(-2) * self.kernel).sum(-1)
        return (F.silu(z) * self.mix).sum(-1)

class ResidualExpert(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x):
        return self.down(F.silu(self.up(x)))

class ResidualMoE(nn.Module):
    """Phase 80 stable per-row routing and centered top-2 blend, no capacity drops."""
    def __init__(self, d, h, *, jitter, generator):
        super().__init__()
        self.router = nn.Linear(d, EXPERTS, bias=False)
        self.experts = nn.ModuleList(ResidualExpert(d, h) for _ in range(EXPERTS))
        with torch.no_grad():
            self.router.weight.copy_(torch.randn(self.router.weight.shape, generator=generator) * jitter)

    def forward(self, rows):
        if rows.ndim != 2:
            raise ValueError('routing requires a [rows,width] tensor')
        if not rows.shape[0]:
            zero = rows.new_zeros((), dtype=torch.float32)
            return rows, zero, zero, rows.new_zeros((EXPERTS,), dtype=torch.long)
        logits = self.router(rows).float()
        selected = logits.argsort(dim=-1, descending=True, stable=True)[:, :TOP_K]
        weights = logits.gather(1, selected).softmax(-1)
        flat = selected.flatten()
        counts = flat.bincount(minlength=EXPERTS)
        order = flat.argsort(stable=True)
        groups = rows.index_select(0, order // TOP_K).split(counts.tolist())
        outputs = [expert(group) for expert, group in zip(self.experts, groups, strict=True) if len(group)]
        packed = torch.cat(outputs)
        values = torch.empty_like(packed).index_copy(0, order, packed).reshape(len(rows), TOP_K, rows.shape[-1])
        # Phase 80 centered blend: identical expert outputs survive exactly.
        reference = values[:, 0]
        delta = reference + ((values.float() - reference.float()[:, None]) * weights[:, :, None]).sum(1).to(reference.dtype)
        load = counts.float() / flat.numel()
        balance = EXPERTS * (logits.softmax(-1).mean(0) * load).sum()
        z = logits.logsumexp(-1).square().mean()
        return delta.to(rows.dtype), balance, z, counts


def _validate_parent(parent, full):
    if len(parent.layers) != LAYERS or parent.boundary_upper_start != CUT or not parent.lower_dim:
        raise ValueError('requires a Phase 71 16-layer cut-4 narrow stem')
    if parent.boundary_mode != 'structural' or parent.boundary_up_proj is None or parent.boundary_down_proj is None:
        raise ValueError('unsupported native boundary interface')
    if parent.emb.num_embeddings != 256 or parent.emb.weight.dtype != torch.float32 or parent.emb.weight.device.type != 'cpu':
        raise ValueError('requires CPU FP32 restored native raw-byte weights')
    if full and (parent.lower_dim, parent.lower_heads, parent.dim, parent.layers[CUT].attn.num_heads) != (768, 12, 1024, 16):
        raise ValueError('source geometry differs from the declared full-size candidate')
    for i, layer in enumerate(parent.layers):
        d = parent.lower_dim if i < CUT else parent.dim
        ffn = layer.ffn
        if not isinstance(ffn.fc1, nn.Linear) or not isinstance(ffn.fc2, nn.Linear):
            raise ValueError('dense native FFN required; no Monarch conversion')
        if (ffn.fc1.in_features, ffn.fc1.out_features, ffn.fc2.in_features, ffn.fc2.out_features) != (d, 2*d, 2*d, d):
            raise ValueError('native FFN geometry differs from frozen multiplier-2 contract')
        if torch.isnan(ffn.tau_eval).any():
            raise ValueError('invalid native gate threshold')
        if any(p.dtype != torch.float32 or p.device.type != 'cpu' or not torch.isfinite(p).all() for p in layer.parameters()):
            raise ValueError('nonfinite or non-CPU-FP32 source weights')
    if any(not torch.isfinite(p).all() for p in parent.parameters()):
        raise ValueError('nonfinite source weights')

class ResidualCore(nn.Module):
    def __init__(self, parent, *, seed=165, router_jitter=0., residual_hidden=None, full=True, copy_parent=True):
        super().__init__()
        _validate_parent(parent, full)
        if type(seed) is not int or not math.isfinite(router_jitter) or not 0 <= router_jitter <= .001:
            raise ValueError('invalid seed or router jitter')
        h = parent.dim if residual_hidden is None else residual_hidden
        if type(h) is not int or h != parent.dim:
            raise ValueError('residual hidden width is frozen to native upper width')
        self.base = deepcopy(parent) if copy_parent else parent
        self.residual_hidden = h
        self.grad_checkpoint = False
        self.full = full
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed ^ 0x165)
            self.motif = Motif(parent.lower_dim)
            self.moe = nn.ModuleList(ResidualMoE(parent.dim, h, jitter=router_jitter, generator=generator) for _ in range(LAYERS-CUT))
        # Unified.restore freezes native weights. Enable continuation explicitly;
        # the source remains unchanged when copy_parent=True.
        self.requires_grad_(True)
        self.train(parent.training)

    @property
    def context(self):
        return self.base.max_seq_len

    def _upper(self, layer, router, x, mask, valid):
        y = layer.attention_residual(x, mask)
        normalized = layer.ffn_norm(y)
        dense, _, deep = layer.ffn(normalized, valid_length=x.shape[1])
        select = deep & valid
        delta, balance, z, counts = router(normalized[select])
        extra = torch.zeros_like(dense)
        extra[select] = delta.to(extra.dtype)
        return y + layer.ffn_drop(dense + extra), balance, z, counts

    def forward(self, ids, targets=None, *, return_native_aux=False):
        """Training only. Preserve native padded boundary geometry and route only real rows."""
        if not self.training:
            raise ValueError('use Session for exact streaming evaluation')
        if ids.ndim != 2 or ids.dtype != torch.long or not ids.numel() or ids.shape[1] > self.context or bool(((ids<0)|(ids>255)).any()):
            raise ValueError('expected [batch,sequence] raw-byte int64 input within native context')
        m = self.base
        positions = torch.arange(ids.shape[1], device=ids.device)
        e = m.emb(ids)
        windows = F.pad(e, (0,0,3,0)).unfold(1,4,1).transpose(-1,-2)
        lower = m.drop(e + m.pos_emb(positions[None]) + self.motif(windows))
        mask = None if m.use_sdpa else torch.ones((ids.shape[1],ids.shape[1]),dtype=torch.bool,device=ids.device).triu(1)
        native_aux = lower.new_zeros(())
        for layer in m.layers[:CUT]:
            lower, aux, _ = layer(lower, mask, m.out_norm, m.readout_weight, targets, ids.shape[1])
            native_aux = native_aux + aux
        delim = torch.zeros(256, dtype=torch.bool, device=ids.device)
        delim[list(sorted(STRUCTURAL))] = True
        structural = delim[ids] | (positions == 0)
        recent = torch.where(structural, positions, 0).cummax(1).values
        boundaries = (positions - recent).remainder(m.boundary_stride_cap) == 0
        ranks = boundaries.cumsum(1) - 1
        rows, pos = boundaries.nonzero(as_tuple=True)
        rank = ranks[rows,pos]
        width = int(ranks[:,-1].max()) + 1
        upper = lower.new_zeros((ids.shape[0],width,m.dim))
        upper[rows,rank] = m.boundary_up_proj(lower[rows,pos]).to(upper.dtype)
        valid = torch.zeros(upper.shape[:2],dtype=torch.bool,device=ids.device)
        valid[rows,rank] = True
        upper_mask = None if m.use_sdpa else torch.ones((width,width),dtype=torch.bool,device=ids.device).triu(1)
        balances, zs, counts = [], [], []
        for layer, router in zip(m.layers[CUT:],self.moe,strict=True):
            fn = partial(self._upper,layer,router)
            upper,b,z,c = checkpoint(fn,upper,upper_mask,valid,use_reentrant=False) if self.grad_checkpoint else fn(upper,upper_mask,valid)
            balances.append(b); zs.append(z); counts.append(c)
        compact = lower.new_zeros((ids.shape[0],width,lower.shape[-1]))
        compact[rows,rank] = m.boundary_down_proj(upper[rows,rank]).to(compact.dtype)
        carried = compact.gather(1,ranks.unsqueeze(-1).expand(-1,-1,lower.shape[-1]))
        out = m.out_norm(lower + m.boundary_gate.tanh() * carried)
        result = (F.linear(out,m.readout_weight),torch.stack(balances).mean(),torch.stack(zs).mean(),torch.stack(counts))
        return (*result,native_aux/LAYERS) if return_native_aux else result

    def loss(self, ids, targets, *, balance_coeff=.01, z_coeff=.001):
        if targets.shape != ids.shape or targets.dtype != torch.long or bool(((targets<0)|(targets>255)).any()):
            raise ValueError('expected aligned next-byte targets')
        if any(not math.isfinite(x) or x < 0 for x in (balance_coeff,z_coeff)):
            raise ValueError('invalid router loss coefficient')
        logits,b,z,counts,native_aux = self(ids,targets,return_native_aux=True)
        return F.cross_entropy(logits.flatten(0,1).float(),targets.flatten())+native_aux+balance_coeff*b+z_coeff*z,counts

    def optimizer(self, *, lr, factory=None):
        # Caller-supplied optimizer factory; no dependency installation or network.
        factory = torch.optim.AdamW if factory is None else factory
        if not math.isfinite(lr) or lr <= 0: raise ValueError('invalid learning rate')
        return factory((p for p in self.parameters() if p.requires_grad),lr=lr)

class MirroredKV:
    def __init__(self, layer, capacity, dtype, device):
        self.cap=capacity;self.start=0;self.size=0;self.positions=deque()
        shape=(1,layer.attn.num_heads,2*capacity,layer.attn.head_dim)
        self.k=torch.empty(shape,dtype=dtype,device=device);self.v=torch.empty_like(self.k)

    def evict(self,p):
        while self.positions and self.positions[0] <= p-self.cap:
            self.positions.popleft();self.start=(self.start+1)%self.cap;self.size-=1

    def append(self,k,v,p):
        self.evict(p)
        if self.size >= self.cap: raise RuntimeError('ring overflow')
        j=(self.start+self.size)%self.cap
        for src,dst in ((k,self.k),(v,self.v)):
            dst[:,:,j:j+1].copy_(src);dst[:,:,j+self.cap:j+self.cap+1].copy_(src)
        self.positions.append(p);self.size+=1

    def view(self, *, physical=False):
        # Native lower cache uses physical slot order after wrap; keep this
        # exact FP32 reduction order in verification mode. Upper is chronological.
        j=0 if physical else self.start
        return self.k[:,:,j:j+self.size],self.v[:,:,j:j+self.size]

    @property
    def nbytes(self): return self.k.nbytes+self.v.nbytes

class Session:
    def __init__(self,model,*,kv_dtype=torch.bfloat16):
        if model.training or kv_dtype not in (torch.float32,torch.bfloat16):
            raise ValueError('eval model and supported KV dtype required')
        if kv_dtype == torch.float32 and model.base.emb.weight.dtype != torch.float32:
            raise ValueError('FP32 verification requires FP32 model')
        self.model=model;self.kv_dtype=kv_dtype;self.position=0;self.last_boundary=0;self.carry=None;self.history=deque(maxlen=3)
        self.kv=[MirroredKV(l,model.context,kv_dtype,model.base.emb.weight.device) for l in model.base.layers]

    def _layer(self,i,x):
        layer=self.model.base.layers[i];a=layer.attn
        packed=F.linear(layer.attn_norm(x),a.in_proj_weight,a.in_proj_bias)
        q,k,v=packed.unflatten(-1,(3,a.num_heads,-1)).unsqueeze(3).unbind(1)
        cache=self.kv[i];cache.append(k,v,self.position)
        keys,values=cache.view(physical=i<CUT and self.kv_dtype==torch.float32)
        attended=F.scaled_dot_product_attention(q,keys.to(q.dtype),values.to(q.dtype)).reshape(1,-1)
        x=x+a.out_proj(attended)
        ffn=layer.ffn; n=layer.ffn_norm(x)
        if not ffn.enable_skip or bool((ffn.gate_scores(n)>=ffn.tau_eval).item()):
            dense=ffn.fc2(F.silu(ffn.fc1(n)))
            if i>=CUT: dense=dense+self.model.moe[i-CUT](n)[0]
            x=x+dense
        return x

    @torch.inference_mode()
    def step(self,b):
        if self.model.training or type(b) is not int or not 0<=b<=255:
            raise ValueError('eval model and raw byte required')
        m=self.model.base;p=self.position;e=m.emb.weight[b]
        past=[m.emb.weight[x] for x in self.history]+[e]
        win=torch.stack([torch.zeros_like(e)]*(4-len(past))+past)
        lower=(e+m.pos_emb.weight[p%self.model.context]+self.model.motif(win))[None]
        for cache in self.kv: cache.evict(p)
        for i in range(CUT): lower=self._layer(i,lower)
        if p==0 or b in STRUCTURAL or p-self.last_boundary==m.boundary_stride_cap:
            upper=m.boundary_up_proj(lower)
            for i in range(CUT,LAYERS): upper=self._layer(i,upper)
            self.carry=m.boundary_down_proj(upper);self.last_boundary=p
        self.history.append(b);self.position+=1
        return F.linear(m.out_norm(lower+m.boundary_gate.tanh()*self.carry),m.readout_weight)[0]

    def prefill(self,raw):
        if not isinstance(raw,bytes) or not raw: raise ValueError('nonempty bytes required')
        return torch.stack([self.step(b) for b in raw])


def load_native(path, *, sha256, seed=165, router_jitter=0., full=True):
    """Native exact loader; only neural weights are transferred, never the live cursor."""
    from nexus_expanse.snapshot_io import read_snapshot
    from nexus_expanse.unified import NexusExpanseUnified
    if not isinstance(sha256,str) or len(sha256)!=64 or any(c not in '0123456789abcdefABCDEF' for c in sha256):
        raise ValueError('source SHA-256 required')
    raw=read_snapshot(Path(path),NexusExpanseUnified.SNAPSHOT_LIMIT,sha256)
    source=NexusExpanseUnified.restore(raw)
    if source.snapshot_quant not in ('fp32','int8'): raise ValueError('requires native FP32 or INT8 source')
    return source,ResidualCore(source.backbone,seed=seed,router_jitter=router_jitter,full=full).eval()


def verify_zero_shock(source, candidate, probes):
    """Compare native raw neural logits in FP32, not mixed episodic forecasts."""
    if source.training or candidate.training: raise ValueError('evaluation models required')
    worst=0.
    for raw in probes:
        if not isinstance(raw,bytes) or not raw: raise ValueError('nonempty byte probe required')
        ref=source.new_kv_cache();dst=Session(candidate,kv_dtype=torch.float32)
        for b in raw:
            a=ref.append(b);y=dst.step(b)
            if not torch.isfinite(a).all() or not torch.isfinite(y).all():
                raise AssertionError('nonfinite FP32 comparison')
            worst=max(worst,float((a-y).abs().max()))
    if worst!=0.: raise AssertionError(f'FP32 step-0 mismatch: {worst}')
    return worst


def budget(parameters, seq, *, lower=768, upper=1024, lower_heads=12, upper_heads=16, moments_bytes=8, batch=1):
    """Explicit conservative planning terms, not an allocator measurement.

    Assumes FP32 masters/grads, BF16 cast copies, math attention allowance,
    all upper positions boundaries, upper checkpointing, and 1 GiB reserve.
    Optimizer foreach temporaries, external CUDA allocations and fragmentation
    may exceed the reserve. Use measured max allocated AND reserved separately.
    """
    if any(type(x) is not int or x<=0 for x in (parameters,seq,lower,upper,lower_heads,upper_heads,batch)) or moments_bytes not in (2,8):
        raise ValueError('invalid budget geometry')
    d=dict(parameters=4*parameters,gradients=4*parameters,optimizer_moments=moments_bytes*parameters,bf16_casts=2*parameters,
           lower_activations=batch*seq*4*32*CUT*(lower+2*lower),upper_checkpoint_inputs=batch*seq*4*(LAYERS-CUT)*upper,
           upper_recompute=batch*seq*4*32*(upper+2*upper+TOP_K*upper),
           attention=batch*seq*seq*4*(CUT*lower_heads+upper_heads),reserve=2**30)
    return {**d,'total_bytes':sum(d.values()),'total_mib':sum(d.values())/2**20}
