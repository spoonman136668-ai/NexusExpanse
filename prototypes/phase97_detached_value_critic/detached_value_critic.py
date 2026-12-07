"""Phase 97 standalone reference; no production model or donor dependencies.

The only trainable auxiliary module is the critic. All sequences contain bytes,
not a special padding/BOS/EOS token. Lengths, not token IDs, identify padding.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

BASE_PARAMS = 122_100_000
MAX_CRITIC_PARAMS = BASE_PARAMS // 500  # 0.2%


@dataclass(frozen=True)
class LMOutput:
    logits: Tensor
    hidden: Tensor
    kv: tuple[Tensor, Tensor] | None


class ToyRawByteTransformer(nn.Module):
    """One causal attention block, raw 256-way LM, explicit optional KV cache.

    This is an adapter example, not a replica of NexusExpanse. Right-padding
    does not affect earlier real bytes; never score the padded suffix.
    """
    def __init__(self, d_model: int = 32, heads: int = 4, max_length: int = 256):
        super().__init__()
        if d_model < 1 or heads < 1 or d_model % heads or max_length < 1:
            raise ValueError("invalid transformer dimensions")
        self.d_model, self.heads, self.max_length = d_model, heads, max_length
        self.byte = nn.Embedding(256, d_model)
        self.pos = nn.Embedding(max_length, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ff = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2*d_model),
                                nn.GELU(), nn.Linear(2*d_model, d_model))
        self.final = nn.LayerNorm(d_model)
        self.lm = nn.Linear(d_model, 256, bias=False)

    def forward(self, ids: Tensor, *, past: tuple[Tensor, Tensor] | None = None,
                use_cache: bool = False) -> LMOutput:
        if ids.ndim != 2 or ids.dtype != torch.long or ids.shape[1] == 0:
            raise ValueError("expected nonempty [batch,time] long byte IDs")
        if bool(((ids < 0) | (ids > 255)).any()):
            raise ValueError("IDs must be raw bytes")
        b, t = ids.shape
        offset = 0 if past is None else past[0].shape[-2]
        if offset + t > self.max_length:
            raise ValueError("sequence exceeds max_length")
        p = torch.arange(offset, offset+t, device=ids.device)
        x = self.byte(ids) + self.pos(p)
        q, k, v = self.qkv(self.norm(x)).reshape(b,t,3,self.heads,-1).permute(2,0,3,1,4).unbind(0)
        if past is not None:
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
        allowed = torch.arange(offset+t, device=ids.device)[None,:] <= p[:,None]
        a = (q @ k.transpose(-2,-1)) / math.sqrt(q.shape[-1])
        a = a.masked_fill(~allowed, -torch.inf).softmax(-1)
        x = x + self.proj((a @ v).transpose(1,2).reshape(b,t,self.d_model))
        hidden = self.final(x + self.ff(x))
        return LMOutput(self.lm(hidden), hidden, (k,v) if use_cache else None)


class DetachedValueCritic(nn.Module):
    """Read-only hidden features -> logits; forward returns pass probability.

    Optional boundary mean blends with end state without increasing width or
    trainable parameters. boundary_mask must be causal and prompt/completion
    scope must be chosen by the caller. No boundary states are cached here.
    """
    def __init__(self, d_model: int, *, base_params: int = BASE_PARAMS):
        super().__init__()
        if d_model < 1 or base_params < 1 or 128*d_model+257 > base_params//500:
            raise ValueError("critic exceeds 0.2% parameter budget")
        self.d_model = d_model
        self.base_params = base_params
        self.mlp = nn.Sequential(nn.Linear(d_model,128), nn.GELU(), nn.Linear(128,1))

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def features(self, hidden: Tensor, lengths: Tensor | None = None,
                 boundary_mask: Tensor | None = None) -> Tensor:
        h = hidden.detach()  # BEFORE gathering/pooling; no base gradient graph
        if h.ndim not in (2,3) or h.shape[-1] != self.d_model:
            raise ValueError("wrong hidden width")
        if h.ndim == 2:
            if lengths is not None or boundary_mask is not None:
                raise ValueError("end states do not accept masks/lengths")
            return h
        if h.ndim != 3 or lengths is None:
            raise ValueError("sequence states require [batch] lengths")
        b,t,_ = h.shape
        if lengths.dtype != torch.long or lengths.shape != (b,) or lengths.device != h.device:
            raise ValueError("invalid lengths")
        if bool(((lengths < 1) | (lengths > t)).any()):
            raise ValueError("length out of range")
        end = h[torch.arange(b,device=h.device), lengths-1]
        if boundary_mask is None:
            return end
        if boundary_mask.shape != (b,t) or boundary_mask.dtype != torch.bool or boundary_mask.device != h.device:
            raise ValueError("invalid boundary mask")
        mask = boundary_mask & (torch.arange(t,device=h.device)[None,:] < lengths[:,None])
        count = mask.sum(1,keepdim=True)
        mean = h.masked_fill(~mask[...,None],0).sum(1) / count.clamp_min(1)
        return torch.where(count > 0, (end+mean)*0.5, end)

    def logits(self, hidden: Tensor, lengths: Tensor | None = None,
               boundary_mask: Tensor | None = None) -> Tensor:
        return self.mlp(self.features(hidden,lengths,boundary_mask)).squeeze(-1)

    def forward(self, hidden: Tensor, lengths: Tensor | None = None,
                boundary_mask: Tensor | None = None) -> Tensor:
        return self.logits(hidden,lengths,boundary_mask).sigmoid()


def critic_loss(logits: Tensor, labels: Tensor, *, pairs: Tensor | None = None,
                pairwise_weight: float = 0.0) -> Tensor:
    """Pairs are explicit [chosen_index,rejected_index] within the same prompt.

    Pairwise loss is ranking-only; BCE is retained for probability estimation.
    The caller owns verifier labels and same-prompt provenance.
    """
    if logits.ndim != 1 or logits.numel() == 0 or logits.shape != labels.shape:
        raise ValueError("expected matching nonempty 1D logits and labels")
    if not math.isfinite(pairwise_weight) or pairwise_weight < 0:
        raise ValueError("invalid pairwise weight")
    labels = labels.detach()
    if not bool(((labels == 0) | (labels == 1)).all()):
        raise ValueError("labels must be binary verifier outcomes")
    labels = labels.to(device=logits.device,dtype=logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits,labels)
    if pairwise_weight:
        if pairs is None or pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long or not pairs.numel():
            raise ValueError("nonempty long [P,2] pairs required")
        pairs = pairs.to(logits.device)
        if bool(((pairs < 0) | (pairs >= logits.numel())).any()):
            raise ValueError("pair index out of range")
        c,r = pairs.unbind(1)
        if not bool(((labels[c] == 1) & (labels[r] == 0)).all()):
            raise ValueError("pairs must be verified pass > fail")
        loss = loss + pairwise_weight * F.softplus(logits[r]-logits[c]).mean()
    return loss


def train_critic_step(critic: DetachedValueCritic, optimizer: torch.optim.Optimizer,
                      hidden: Tensor, labels: Tensor, *, lengths: Tensor | None = None,
                      boundary_mask: Tensor | None = None, pairs: Tensor | None = None,
                      pairwise_weight: float = 0.0) -> float:
    expected = {id(p) for p in critic.parameters()}
    actual = [id(p) for g in optimizer.param_groups for p in g['params']]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("optimizer must own exactly the critic parameters")
    loss = critic_loss(critic.logits(hidden,lengths,boundary_mask),labels,
                       pairs=pairs,pairwise_weight=pairwise_weight)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def pack_candidates(prompt: bytes, candidates: Sequence[bytes], device: torch.device) -> tuple[Tensor,Tensor]:
    if not isinstance(prompt,bytes) or not prompt or not candidates:
        raise ValueError("nonempty byte prompt and candidates required")
    if any(not isinstance(c,bytes) or not c for c in candidates):
        raise ValueError("all completions must be nonempty bytes")
    rows = [list(prompt+c) for c in candidates]
    lengths = torch.tensor([len(r) for r in rows],device=device,dtype=torch.long)
    width = max(map(len,rows))
    ids = torch.tensor([r+[0]*(width-len(r)) for r in rows],device=device,dtype=torch.long)
    return ids,lengths


@dataclass(frozen=True)
class Selection:
    candidate: bytes
    critic_index: int
    logprob_index: int
    probabilities: tuple[float,...]
    mean_logprobs: tuple[float,...]
    value_margin_vs_logprob: float
    logprob_margin_vs_baseline: float
    value_margin_vs_runner_up: float | None


@torch.no_grad()
def best_of_n_select(model: nn.Module, critic: DetachedValueCritic, prompt: bytes,
                     candidates: Sequence[bytes], *, temperature: float = 1.0,
                     boundary_mask: Tensor | None = None) -> Selection:
    """One batched teacher-forced scoring forward; no KV allocation retained.

    Model adapter must return LMOutput-like .logits and .hidden. Model/critic
    must already be in eval mode. Calibration temperature is held-out fitted.
    Logprob uses only completion bytes, including the first, never padding.
    Ties use the first candidate; caller should freeze candidate order.
    """
    if model.training or critic.training:
        raise ValueError("model and critic must be in eval mode")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("invalid calibration temperature")
    device = next(model.parameters()).device
    ids,lengths = pack_candidates(prompt,candidates,device)
    out = model(ids,use_cache=False)
    values = (critic.logits(out.hidden,lengths,boundary_mask)/temperature).sigmoid()
    token_lp = out.logits[:,:-1].float().log_softmax(-1).gather(-1,ids[:,1:,None]).squeeze(-1)
    target_pos = torch.arange(1,ids.shape[1],device=device)[None,:]
    valid = (target_pos >= len(prompt)) & (target_pos < lengths[:,None])
    means = token_lp.masked_fill(~valid,0).sum(1)/(lengths-len(prompt))
    if not bool(torch.isfinite(values).all() & torch.isfinite(means).all()):
        raise ValueError("non-finite candidate scores")
    i,j = int(values.argmax()),int(means.argmax())
    vp,lp = tuple(values.tolist()),tuple(means.tolist())
    runner_up = sorted(vp,reverse=True)[1] if len(vp)>1 else None
    return Selection(candidates[i],i,j,vp,lp,vp[i]-vp[j],lp[i]-lp[j],
                     None if runner_up is None else vp[i]-runner_up)


def fit_temperature(logits: Tensor, labels: Tensor) -> float:
    """Deterministic bounded grid fit on a separate calibration split only."""
    z = logits.detach().double().cpu()
    y = labels.detach().double().cpu()
    if z.ndim != 1 or z.shape != y.shape or not z.numel() or not bool(torch.isfinite(z).all()) or not bool(((y==0)|(y==1)).all()) or y.min()==y.max():
        raise ValueError("calibration needs finite logits and both binary classes")
    grid = torch.exp(torch.linspace(-3,3,241,dtype=torch.float64))
    grid[120] = 1.0
    losses = F.binary_cross_entropy_with_logits(z[None,:]/grid[:,None],y.expand(grid.numel(),-1),reduction='none').mean(1)
    return float(grid[losses.argmin()])


def expected_calibration_error(probabilities: Tensor, labels: Tensor, *, bins: int = 15) -> float:
    """Equal-width binary ECE; endpoints 0 and 1 belong to first/last bins."""
    p = probabilities.detach().double().cpu()
    y = labels.detach().double().cpu()
    if (bins < 1 or p.ndim != 1 or p.shape != y.shape or not p.numel()
            or not bool(torch.isfinite(p).all()) or not bool(((p>=0)&(p<=1)).all())
            or not bool(((y==0)|(y==1)).all())):
        raise ValueError("invalid ECE inputs")
    index = (p*bins).long().clamp_max(bins-1)
    ece = 0.0
    for j in range(bins):
        mask = index == j
        if bool(mask.any()):
            ece += float(mask.double().mean() * (p[mask].mean()-y[mask].mean()).abs())
    return ece


# Canonical non-pickle binary layout: magic + width + base count + float64
# temperature; then four fixed-order tensors, each float32 scale + signed bytes.
# Round-trip identity applies to quantized bytes, not original FP weights.
_MAGIC = b'NXV97\x01\x00\x00'
_HEADER = struct.Struct('<8sIQd')


@dataclass(frozen=True)
class Int8Critic:
    d_model: int
    base_params: int
    temperature: float
    tensors: tuple[tuple[float,bytes],...]

    def to_bytes(self) -> bytes:
        if (not 1 <= self.d_model <= 1_000_000 or not 1 <= self.base_params < 2**64
                or 128*self.d_model+257 > self.base_params//500
                or not math.isfinite(self.temperature) or self.temperature <= 0):
            raise ValueError("invalid INT8 header")
        sizes = (128*self.d_model,128,128,1)
        if len(self.tensors) != 4:
            raise ValueError("expected four tensors")
        parts = [_HEADER.pack(_MAGIC,self.d_model,self.base_params,self.temperature)]
        for (scale,raw),size in zip(self.tensors,sizes):
            if not math.isfinite(scale) or scale <= 0 or len(raw)!=size or b'\x80' in raw:
                raise ValueError("invalid quantized tensor")
            packed = struct.pack('<f',scale)
            canonical = struct.unpack('<f',packed)[0]
            if not math.isfinite(canonical) or canonical <= 0:
                raise ValueError("invalid float32 scale")
            parts.extend((packed,raw))
        return b''.join(parts)

    @classmethod
    def from_bytes(cls, blob: bytes) -> Int8Critic:
        if len(blob)<_HEADER.size:
            raise ValueError("truncated INT8 header")
        magic,d,base,temp = _HEADER.unpack_from(blob)
        if magic != _MAGIC or d<1 or d>1_000_000 or 128*d+257>base//500:
            raise ValueError("invalid INT8 header")
        sizes = (128*d,128,128,1)
        if len(blob)!=_HEADER.size+16+sum(sizes):
            raise ValueError("incorrect INT8 payload length")
        offset = _HEADER.size
        tensors = []
        for size in sizes:
            scale, = struct.unpack_from('<f',blob,offset)
            offset += 4
            tensors.append((scale,blob[offset:offset+size]))
            offset += size
        obj = cls(d,base,temp,tuple(tensors))
        if obj.to_bytes()!=blob:
            raise ValueError("noncanonical INT8 payload")
        return obj

    def to_model(self) -> DetachedValueCritic:
        """Dequantizes for reference FP32 inference; not an INT8 compute kernel."""
        self.to_bytes()
        # Do not consume the caller's CPU RNG merely to restore parameters.
        with torch.random.fork_rng(devices=[]):
            model = DetachedValueCritic(self.d_model,base_params=self.base_params)
        with torch.no_grad():
            for p,(scale,raw) in zip(model.parameters(),self.tensors):
                q = torch.frombuffer(bytearray(raw),dtype=torch.int8).clone().reshape(p.shape)
                p.copy_(q.float()*scale)
        return model.eval()


def quantize_int8(critic: DetachedValueCritic, *, temperature: float = 1.0) -> Int8Critic:
    tensors = []
    for p in critic.parameters():
        w = p.detach().float().cpu().contiguous()
        if not bool(torch.isfinite(w).all()):
            raise ValueError("cannot quantize non-finite weights")
        scale = max(float(w.abs().max())/127,torch.finfo(torch.float32).tiny)
        scale = struct.unpack('<f',struct.pack('<f',scale))[0]
        q = (w/scale).round().clamp(-127,127).to(torch.int8)
        raw = bytes(q.reshape(-1).view(torch.uint8).tolist())
        tensors.append((scale,raw))
    obj = Int8Critic(critic.d_model,critic.base_params,temperature,tuple(tensors))
    return Int8Critic.from_bytes(obj.to_bytes())
