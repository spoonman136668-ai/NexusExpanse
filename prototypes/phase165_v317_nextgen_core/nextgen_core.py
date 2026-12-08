"""Phase 165 isolated raw-byte reference. No native model or teacher imports."""
from dataclasses import dataclass, asdict
from collections import deque
import json
import torch
from torch import nn
from torch.nn import functional as F

STRUCTURAL = frozenset(b" \n\t\r.,;:()[]{}=+-*/<>")
LAYERS, CUT = 16, 4

@dataclass(frozen=True)
class Config:
    lower_dim: int = 768
    lower_heads: int = 12
    upper_dim: int = 1024
    upper_heads: int = 16
    lower_hidden: int = 1536
    expert_hidden: int = 1280
    experts: int = 8
    top_k: int = 2
    context: int = 2048
    stride_cap: int = 16
    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in asdict(self).values()):
            raise ValueError('positive integer geometry required')
        if (self.lower_dim % self.lower_heads or self.upper_dim % self.upper_heads
                or self.top_k != 2 or self.experts < 2 or self.stride_cap > self.context):
            raise ValueError('invalid heads, experts, or boundary stride')

class Motif(nn.Module):
    """Four depthwise nonlinear branches; zero kernels, nonzero mixing."""
    def __init__(self, d):
        super().__init__()
        self.kernel = nn.Parameter(torch.zeros(d, 4, 4))
        self.mix = nn.Parameter(torch.full((d, 4), .25))
    def forward(self, windows):
        # [..., 4 time taps, d channels], oldest first. No future tap.
        z = (windows.transpose(-1,-2).unsqueeze(-2) * self.kernel).sum(-1)
        return (F.silu(z) * self.mix).sum(-1)

class FFN(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.up = nn.Linear(d,h,bias=False); self.down = nn.Linear(h,d,bias=False)
    def forward(self,x): return self.down(F.silu(self.up(x)))

class MoE(nn.Module):
    def __init__(self,c):
        super().__init__(); self.router = nn.Linear(c.upper_dim,c.experts,bias=False)
        self.experts = nn.ModuleList(FFN(c.upper_dim,c.expert_hidden) for _ in range(c.experts))
        self.k = c.top_k
    def forward(self,x):
        # Stable tie break by expert index; per-row routing, no capacity drops.
        scores = self.router(x).float()
        idx = scores.argsort(dim=-1,descending=True,stable=True)[...,:self.k]
        weights = scores.gather(-1,idx).softmax(-1).to(x.dtype)
        flat=x.reshape(-1,x.shape[-1]); ids=idx.reshape(-1,self.k); w=weights.reshape(-1,self.k)
        # Dispatch selected rows only. Accumulate in fixed expert order.
        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            rows, slots = (ids == i).nonzero(as_tuple=True)
            if rows.numel():
                part = expert(flat.index_select(0,rows)) * w[rows,slots,None]
                out = out.index_add(0,rows,part.to(out.dtype))
        # Aux gradients may couple examples, but never feed back into logits.
        fraction = F.one_hot(ids,len(self.experts)).float().mean((0,1))
        balance = len(self.experts) * (scores.softmax(-1).reshape(-1,len(self.experts)).mean(0)*fraction).sum()
        z = scores.logsumexp(-1).square().mean()
        return out.reshape_as(x), balance, z, idx

class Layer(nn.Module):
    def __init__(self,d,h,ffn):
        super().__init__(); self.h=h; self.d=d
        self.norm1=nn.LayerNorm(d); self.norm2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d,bias=False); self.proj=nn.Linear(d,d,bias=False); self.ffn=ffn
    def qkv_rows(self,x):
        # [T,d] -> [heads,T,head_dim]
        return tuple(t.reshape(-1,self.h,self.d//self.h).transpose(0,1) for t in self.qkv(self.norm1(x)).chunk(3,-1))
    def finish(self,x,q,k,v,mask=None):
        a=F.scaled_dot_product_attention(q,k.to(q.dtype),v.to(q.dtype),attn_mask=mask)
        y=x+self.proj(a.transpose(0,1).reshape_as(x)); n=self.norm2(y)
        if isinstance(self.ffn,MoE):
            f,b,z,ids=self.ffn(n); return y+f,b,z,ids
        return y+self.ffn(n),None,None,None
    def train_rows(self,x,positions,window):
        q,k,v=self.qkv_rows(x)
        diff=positions[:,None]-positions[None,:]; mask=(diff>=0)&(diff<window)
        return self.finish(x,q,k.to(torch.bfloat16),v.to(torch.bfloat16),mask)

class Core(nn.Module):
    def __init__(self,c=Config()):
        super().__init__(); self.c=c
        self.emb=nn.Embedding(256,c.lower_dim); self.pos=nn.Embedding(c.context,c.lower_dim)
        self.motif=Motif(c.lower_dim)
        self.layers=nn.ModuleList([Layer(c.lower_dim,c.lower_heads,FFN(c.lower_dim,c.lower_hidden)) for _ in range(CUT)]+[Layer(c.upper_dim,c.upper_heads,MoE(c)) for _ in range(LAYERS-CUT)])
        self.up=nn.Linear(c.lower_dim,c.upper_dim,bias=False); self.down=nn.Linear(c.upper_dim,c.lower_dim,bias=False)
        self.gate=nn.Parameter(torch.tensor(.5)); self.norm=nn.LayerNorm(c.lower_dim)
        self._init_weights()
    def _init_weights(self):
        import math
        res_std = 0.02 / math.sqrt(2 * LAYERS)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.down.weight, mean=0.0, std=res_std)
        for layer in self.layers:
            nn.init.normal_(layer.qkv.weight, mean=0.0, std=0.02)
            nn.init.normal_(layer.proj.weight, mean=0.0, std=res_std)
            if isinstance(layer.ffn, MoE):
                nn.init.normal_(layer.ffn.router.weight, mean=0.0, std=0.01)
                for exp in layer.ffn.experts:
                    nn.init.normal_(exp.up.weight, mean=0.0, std=0.02)
                    nn.init.normal_(exp.down.weight, mean=0.0, std=res_std)
            else:
                nn.init.normal_(layer.ffn.up.weight, mean=0.0, std=0.02)
                nn.init.normal_(layer.ffn.down.weight, mean=0.0, std=res_std)
    def readout(self,lower,carried): return F.linear(self.norm(lower+self.gate.tanh()*carried),self.emb.weight)
    def boundaries(self,raw):
        last=0; positions=[]
        for i,b in enumerate(raw):
            if i==0 or b in STRUCTURAL or i-last==self.c.stride_cap:
                positions.append(i);last=i
        return positions
    def forward(self,ids,*,motif=True):
        """Differentiable teacher-free next-byte logits + router auxiliary terms.

        Per-example packing avoids padding routes. Training accepts windows up to context.
        Exact numerical replay is the streaming evaluation contract, not fused training.
        """
        if ids.ndim!=2 or ids.dtype!=torch.long or not ids.numel() or ids.shape[1]>self.c.context or bool(((ids<0)|(ids>255)).any()):
            raise ValueError('expected nonempty [B,T] int64 bytes within context')
        outputs=[]; balances=[]; zs=[]
        for row in ids:
            positions=torch.arange(len(row),device=row.device); raw=row.tolist(); e=self.emb(row)
            lower=e+self.pos(positions)
            if motif:
                padded=F.pad(e,(0,0,3,0)); windows=padded.unfold(0,4,1).transpose(-1,-2)
                lower=lower+self.motif(windows)
            for layer in self.layers[:CUT]: lower,*_=layer.train_rows(lower,positions,self.c.context)
            bp=self.boundaries(raw); p=torch.tensor(bp,device=row.device); upper=self.up(lower.index_select(0,p))
            for layer in self.layers[CUT:]:
                upper,b,z,_=layer.train_rows(upper,p,self.c.context);balances.append(b);zs.append(z)
            carry=self.down(upper); ranks=torch.searchsorted(p,positions,right=True)-1
            outputs.append(self.readout(lower,carry.index_select(0,ranks)))
        return torch.stack(outputs),torch.stack(balances).mean(),torch.stack(zs).mean()
    def loss(self,ids,targets,*,balance_coeff=.01,z_coeff=.001):
        import math
        if any(not math.isfinite(v) or v<0 for v in (balance_coeff,z_coeff)): raise ValueError('invalid auxiliary weights')
        if targets.shape!=ids.shape or targets.dtype!=torch.long or bool(((targets<0)|(targets>255)).any()): raise ValueError('expected aligned next-byte targets')
        logits,b,z=self(ids)
        return F.cross_entropy(logits.flatten(0,1).float(),targets.flatten())+balance_coeff*b+z_coeff*z

class StaticKV:
    """Mirrored ring: contiguous chronological window, zero cat/gather per step.
    Two physical copies are charged in budget; logical capacity is context.
    """
    def __init__(self,layer,c,device):
        self.cap=c.context; self.start=0; self.size=0; self.positions=deque()
        shape=(layer.h,2*self.cap,layer.d//layer.h)
        self.k=torch.empty(shape,dtype=torch.bfloat16,device=device);self.v=torch.empty_like(self.k)
    def evict(self,p):
        while self.positions and self.positions[0]<=p-self.cap:
            self.positions.popleft();self.start=(self.start+1)%self.cap;self.size-=1
    def append(self,k,v,p):
        self.evict(p)
        if self.size>=self.cap: raise RuntimeError('ring overflow')
        j=(self.start+self.size)%self.cap
        for src,dst in ((k,self.k),(v,self.v)):
            dst[:,j:j+1].copy_(src);dst[:,j+self.cap:j+self.cap+1].copy_(src)
        self.positions.append(p);self.size+=1
    def view(self): return self.k[:,self.start:self.start+self.size],self.v[:,self.start:self.start+self.size]
    @property
    def nbytes(self):return self.k.nbytes+self.v.nbytes

class DynamicKV:
    """Independent chronological cat/slice reference with identical BF16 storage."""
    def __init__(self,layer,c,device):
        self.cap=c.context;self.positions=deque();self.k=torch.empty((layer.h,0,layer.d//layer.h),dtype=torch.bfloat16,device=device);self.v=torch.empty_like(self.k)
    def evict(self,p):
        n=0
        while self.positions and self.positions[0]<=p-self.cap:self.positions.popleft();n+=1
        if n:self.k=self.k[:,n:];self.v=self.v[:,n:]
    def append(self,k,v,p):
        self.evict(p);self.k=torch.cat((self.k,k.to(torch.bfloat16)),dim=1);self.v=torch.cat((self.v,v.to(torch.bfloat16)),dim=1);self.positions.append(p)
    def view(self):return self.k,self.v

class Session:
    def __init__(self,model,*,static=True,motif=True):
        if model.training:raise ValueError('session requires eval model')
        self.model=model;self.c=model.c;self.position=0;self.last_boundary=0;self.carry=None;self.history=deque(maxlen=3);self.motif=motif
        cls=StaticKV if static else DynamicKV;self.kv=[cls(l,self.c,model.emb.weight.device) for l in model.layers]
        self.last_routes=()
    def _layer(self,i,x):
        l=self.model.layers[i];q,k,v=l.qkv_rows(x);cache=self.kv[i];cache.append(k,v,self.position)
        return l.finish(x,q,*cache.view())
    @torch.no_grad()
    def step(self,b):
        if self.model.training or type(b) is not int or not 0<=b<=255:raise ValueError('eval model and raw byte required')
        m=self.model;p=self.position;e=m.emb.weight[b];lower=(e+m.pos.weight[p%self.c.context])[None]
        if self.motif:
            past=[m.emb.weight[x] for x in self.history]+[e];win=torch.stack([torch.zeros_like(e)]*(4-len(past))+past)
            lower=lower+m.motif(win)[None]
        for cache in self.kv:cache.evict(p)
        for i in range(CUT):lower,*_=self._layer(i,lower)
        routes=[]
        if p==0 or b in STRUCTURAL or p-self.last_boundary==self.c.stride_cap:
            upper=m.up(lower)
            for i in range(CUT,LAYERS):
                upper,_,_,ids=self._layer(i,upper);routes.append(ids)
            self.carry=m.down(upper);self.last_boundary=p
        self.last_routes=tuple(routes);self.history.append(b);self.position+=1
        return m.readout(lower,self.carry)[0]
    def prefill(self,raw):
        if not isinstance(raw,bytes) or not raw:raise ValueError('nonempty raw bytes required')
        return torch.stack([self.step(b) for b in raw])

def budget(c=Config(),batch=1,seq=384):
    if type(batch) is not int or type(seq) is not int or batch<1 or not 1<=seq<=c.context:raise ValueError('invalid batch/sequence')
    l,u=c.lower_dim,c.upper_dim
    shared=256*l+c.context*l+20*l+2*l*u+1+2*l+CUT*(4*l*l+4*l+2*l*c.lower_hidden)+(LAYERS-CUT)*(4*u*u+4*u+u*c.experts)
    expert=(LAYERS-CUT)*2*u*c.expert_hidden
    total=shared+expert*c.experts; active=shared+expert*c.top_k
    kv=2*2*2*c.context*(CUT*l+(LAYERS-CUT)*u)
    # Illustrative worst-boundary-count plan, not an allocator measurement.
    # FP32 params/grad/Adam moments, BF16 cast copy, optional FP8 copy.
    persistent=total*19
    # 32 FP32-equivalent saved activations per hidden/expert width, plus explicit
    # attention-score allowance, and 1 GiB runtime/optimizer/allocator reserve.
    activations=batch*seq*4*32*(CUT*(l+c.lower_hidden)+(LAYERS-CUT)*(u+c.top_k*c.expert_hidden))
    scores=batch*seq*seq*4*(CUT*c.lower_heads+(LAYERS-CUT)*c.upper_heads)
    reserve=1024**3; estimate=persistent+activations+scores+reserve
    return dict(total_params=total,active_params_boundary=active,shared_params=shared,expert_params_per_route_index=expert,static_bf16_kv_bytes=kv,logical_bf16_kv_bytes=kv//2,radix_aligned_bytes_per_byte=4*(CUT*l+(LAYERS-CUT)*u)+8*l,batch=batch,seq=seq,persistent_bytes=persistent,activation_bytes=activations,attention_score_bytes=scores,reserve_bytes=reserve,estimated_training_mib=estimate/2**20,training_budget_mib=10240)

if __name__=='__main__':
    print(json.dumps(budget(),indent=2))
