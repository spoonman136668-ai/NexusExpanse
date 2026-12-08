"""Phase 161 bridge: align sparse upper KV to bytes and preserve causal carry.

Long prompts bypass radix entirely; streaming ring itself still supports eviction.
The pinned native Phase 161 source is included unmodified (see provenance).
"""
from dataclasses import asdict
from hashlib import sha256
import json
import torch
from nextgen_core import Session,CUT,LAYERS
from radix_kv_prefix_cache import RadixKVPrefixCache


def state_digest(model):
    h=sha256(json.dumps(asdict(model.c),sort_keys=True).encode())
    for name,t in model.state_dict().items():
        x=t.detach().cpu().contiguous()
        h.update(json.dumps([name,list(x.shape),str(x.dtype)]).encode());h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

class RadixAdapter:
    """Single immutable model, tenant-scoped native cache, private sessions.

    Callers must not mutate weights concurrently or via .data/storage aliases.
    Parameter versions reject normal in-place changes and replaced parameters.
    Cache namespace binds weights, geometry, dtype, device and adapter version.
    """
    def __init__(self,model,*,tenant,block_size=64,max_bytes=64*1024**2):
        if model.training or not isinstance(tenant,str) or not tenant:raise ValueError('eval model and tenant required')
        self.model=model; self.signature=self._signature();w=model.emb.weight
        self.namespace=json.dumps(['phase165/radix-v1',tenant,state_digest(model),str(w.dtype),str(w.device)],separators=(',',':'))
        self.cache=RadixKVPrefixCache(namespace=self.namespace,block_size=block_size,max_bytes=max_bytes)
    def _signature(self):
        return tuple((n,id(t),t._version,t.device,t.dtype) for n,t in self.model.named_parameters())
    def _check(self):
        if self.model.training or self.signature!=self._signature():raise RuntimeError('model changed; create a fresh adapter')
    @torch.no_grad()
    def prefill(self,prompt,*,enabled=True):
        self._check()
        if not isinstance(prompt,bytes) or not prompt:raise ValueError('nonempty raw bytes required')
        m=self.model;s=Session(m);n=len(prompt)
        if not enabled or n>m.c.context:
            return s.prefill(prompt)[-1],s,0
        # Each native edge must have a byte-aligned sequence axis. A 17th
        # auxiliary pair carries lower-width state, not a 17th attention layer.
        carry=m.emb.weight.new_empty((1,n,m.c.lower_dim)); positions=m.boundaries(prompt)
        def forward(suffix,past,start):
            if start:
                if len(past)!=LAYERS+1:raise ValueError('invalid radix state')
                bp=[p for p in positions if p<start]
                for i,cache in enumerate(s.kv):
                    ps=range(start) if i<CUT else bp
                    k,v=past[i]
                    for p in ps:cache.append(k[:,p:p+1],v[:,p:p+1],p)
                carry[:,:start].copy_(past[-1][0]);s.carry=carry[:,start-1].clone();s.last_boundary=bp[-1];s.position=start
                s.history.extend(prompt[max(0,start-3):start])
            rows=[]
            for p,b in enumerate(suffix,start):
                rows.append(s.step(b));carry[:,p].copy_(s.carry[0])
            full=[]
            for i,cache in enumerate(s.kv):
                k,v=cache.view()
                if i<CUT:full.append((k,v));continue
                shape=(k.shape[0],n,k.shape[-1]);a=k.new_zeros(shape);b=v.new_zeros(shape)
                ps=torch.tensor(positions,device=k.device);a.index_copy_(1,ps,k);b.index_copy_(1,ps,v);full.append((a,b))
            full.append((carry,torch.zeros_like(carry)))
            return torch.stack(rows),tuple(full)
        logits,_,reused=self.cache.prefill(prompt,forward,namespace=self.namespace)
        return logits,s,reused
