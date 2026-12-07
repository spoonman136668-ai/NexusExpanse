"""Training-only dual-speed linear synapses; standalone PyTorch CPU reference."""
import copy
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class DualSpeedLinear(nn.Module):
    """Bias and slow weights frozen; only fast weights receive gradients."""
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.slow = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        self.fast = nn.Parameter(torch.zeros_like(self.slow))
        self.register_buffer('bias', None if base.bias is None else base.bias.detach().clone())

    def forward(self, x):
        return F.linear(x, self.slow + self.fast, self.bias)

    @torch.no_grad()
    def collapse(self):
        out = nn.Linear(self.slow.shape[1], self.slow.shape[0], self.bias is not None,
                        device=self.slow.device, dtype=self.slow.dtype)
        out.weight.copy_(self.slow + self.fast)
        if self.bias is not None:
            out.bias.copy_(self.bias)
        return out.train(self.training)

    def penalty(self):
        return self.fast.square().mean()


@torch.no_grad()
def anchor_covariance(features):
    """Uncentered second moment: protects linear outputs, including their mean."""
    x = features.detach().reshape(-1, features.shape[-1]).double()
    if not x.shape[0] or not torch.isfinite(x).all():
        raise ValueError('empty or nonfinite anchor features')
    return x.T @ x / x.shape[0]


@torch.no_grad()
def null_filter(cov, ridge=1e-3):
    """Soft null-space filter ridge*(C+ridge*I)^-1, computed in FP64.

    True null directions pass unchanged; supported directions are attenuated,
    not guaranteed safe. The end-to-end BPB guard is mandatory.
    """
    if (cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not cov.numel()
            or not math.isfinite(ridge) or ridge <= 0):
        raise ValueError('invalid covariance or ridge')
    c = cov.detach().double()
    if not torch.isfinite(c).all() or not torch.allclose(c, c.T, atol=1e-12, rtol=1e-10):
        raise ValueError('nonfinite or nonsymmetric covariance')
    eig, vec = torch.linalg.eigh(c)
    if eig.min() < -1e-10 * max(1., eig.abs().max().item()):
        raise ValueError('covariance is not PSD')
    return (vec * (ridge / (eig.clamp_min(0) + ridge))) @ vec.T


@dataclass(frozen=True)
class SleepResult:
    accepted: bool
    candidate_bpb: float
    drift: float


@torch.no_grad()
def consolidate(layer, cov, score_candidate, warm_bpb, *, alpha=1., ridge=1e-3, max_drift=.01):
    """Evaluate a detached candidate matrix before committing either live tensor.

    Callback takes an independent nn.Linear; it must be pure and score the
    entire model with that replacement. Caller serializes training/export.
    On rejection/exception both live weights and optimizer state are untouched.
    On success caller must clear fast optimizer moments before the next step.
    """
    if (not all(map(math.isfinite, (warm_bpb, alpha, max_drift)))
            or not 0 < alpha <= 1 or not 0 <= max_drift <= .01
            or cov.shape != (layer.fast.shape[1], layer.fast.shape[1])):
        raise ValueError('invalid consolidation contract')
    p = null_filter(cov, ridge).to(layer.fast.device)
    safe = (layer.fast.detach().double() @ p * alpha).to(layer.slow)
    candidate = layer.collapse()
    candidate.weight.copy_(layer.slow + safe)
    if not torch.isfinite(candidate.weight).all():
        return SleepResult(False, math.inf, math.inf)
    bpb = float(score_candidate(candidate))
    drift = bpb - warm_bpb
    accepted = math.isfinite(bpb) and drift <= max_drift
    if accepted:
        layer.slow.copy_(candidate.weight)
        layer.fast.zero_()
        layer.fast.grad = None
    return SleepResult(accepted, bpb, drift)


@torch.no_grad()
def clear_fast(layer, optimizer):
    """Explicit discard after rejection, or clear moments after accepted sleep."""
    layer.fast.zero_()
    layer.fast.grad = None
    optimizer.state.pop(layer.fast, None)


class ByteBrain(nn.Module):
    """Small causal raw-byte network; target is the upper readout only."""
    def __init__(self, width=24, context=32):
        super().__init__()
        self.width, self.context = width, context
        self.embed = nn.Embedding(256, width)
        self.pos = nn.Embedding(context, width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 256)
        self.donor_forward_calls = 0

    def features(self, ids):
        if (ids.ndim != 2 or ids.dtype != torch.long or not 0 < ids.shape[1] <= self.context
                or (ids < 0).any() or (ids > 255).any()):
            raise ValueError('expected raw bytes [batch,time] within context')
        t = ids.shape[1]
        pos = torch.arange(self.context, device=ids.device)
        x = self.embed(F.pad(ids, (0, self.context - t))) + self.pos(pos)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        a = (q @ k.transpose(-1, -2) / math.sqrt(self.width)).masked_fill(pos[None, :] > pos[:, None], -torch.inf)
        h = x + self.attn_out(a.softmax(-1) @ v)
        h = self.norm(h + self.ff(h))
        return h, (k[:, :t].contiguous(), v[:, :t].contiguous())

    def forward(self, ids, return_kv=False):
        h, kv = self.features(ids)
        logits = self.head(h)[:, :ids.shape[1]]
        return (logits, kv) if return_kv else logits


def enable_dual(model):
    out = copy.deepcopy(model).requires_grad_(False)
    out.head = DualSpeedLinear(out.head)
    return out


def export(model):
    """Structural collapse only; caller must qualify effective weights before release."""
    out = copy.deepcopy(model)
    if isinstance(out.head, DualSpeedLinear):
        out.head = out.head.collapse()
    return out.eval()


@torch.no_grad()
def pack_int8(model):
    """Reference symmetric per-tensor codec (not the Nexus release codec)."""
    packed = {}
    for name, tensor in model.state_dict().items():
        x = tensor.detach().cpu().float()
        if not torch.isfinite(x).all():
            raise ValueError('nonfinite weight')
        scale = x.abs().max() / 127
        if scale == 0:
            scale = torch.ones_like(scale)
        packed[name] = ((x / scale).round().clamp(-127, 127).to(torch.int8), scale)
    return packed


@torch.no_grad()
def unpack_int8(model, packed):
    model.load_state_dict({k: q.float() * s for k, (q, s) in packed.items()}, strict=True)
    return model
