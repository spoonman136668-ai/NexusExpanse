"""Phase 131: explicit causal reference attention; PyTorch only."""
import math

import torch
from torch import nn


def _rope(x, start):
    d = x.shape[-1]
    pos = torch.arange(start, start + x.shape[-2], device=x.device).float()
    freq = 10000.0 ** (-torch.arange(0, d, 2, device=x.device).float() / d)
    a = pos[:, None] * freq[None, :]
    u, v = x.float()[..., ::2], x.float()[..., 1::2]
    return torch.stack((u * a.cos() - v * a.sin(), u * a.sin() + v * a.cos()), -1).flatten(-2).to(x.dtype)


def standard_attention(q, k, v, offset=0):
    return _causal_rows(q, k, v, offset, 0.0)


def _causal_rows(q, k, v, offset, cap):
    # Same reduction shape for a query regardless of future sequence length.
    out, peak = [], q.new_zeros((), dtype=torch.float32)
    for i in range(q.shape[-2]):
        end = offset + i + 1
        s = (q[..., i:i+1, :].float() * k[..., :end, :].float()).sum(-1) / math.sqrt(q.shape[-1])
        if cap:
            s = cap * torch.tanh(s / cap)
        peak = torch.maximum(peak, s.detach().abs().amax())
        p = s.softmax(-1)
        out.append((p.unsqueeze(-1) * v[..., :end, :].float()).sum(-2))
    return torch.stack(out, -2).to(q.dtype), peak


class QKNormSoftCap(nn.Module):
    """Inputs [B,H,T,D], cache (post-RoPE K,V); append-only, no sliding window."""
    def __init__(self, heads, head_dim, qk_norm=False, cap=0.0, eps=1e-6):
        super().__init__()
        if heads < 1 or head_dim < 2 or head_dim % 2 or not math.isfinite(cap) or cap < 0 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("invalid attention configuration")
        self.heads, self.head_dim, self.cap, self.eps = heads, head_dim, float(cap), eps
        self.q_scale = nn.Parameter(torch.ones(heads, head_dim)) if qk_norm else None
        self.k_scale = nn.Parameter(torch.ones(heads, head_dim)) if qk_norm else None

    def _norm(self, x, scale):
        if scale is None:
            return x
        f = x.float()
        return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + self.eps) * scale.float()[None, :, None, :]).to(x.dtype)

    def forward(self, q, k, v, cache=None):
        if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or q.shape[1] != self.heads or q.shape[-1] != self.head_dim or q.shape[-2] == 0:
            raise ValueError("expected matching nonempty [B,H,T,D] inputs")
        if not q.is_floating_point() or not (q.dtype == k.dtype == v.dtype and q.device == k.device == v.device):
            raise ValueError("Q/K/V must share floating dtype and device")
        offset = 0
        if cache is not None:
            ck, cv = cache
            if ck.ndim != 4 or ck.shape != cv.shape or ck.shape[:2] != q.shape[:2] or ck.shape[-1] != q.shape[-1] or ck.dtype != k.dtype or cv.dtype != v.dtype or ck.device != k.device or cv.device != v.device:
                raise ValueError("invalid cache")
            offset = ck.shape[-2]
        # Disable autocast for the numerically sensitive reference operations.
        with torch.autocast(device_type=q.device.type, enabled=False):
            q = _rope(self._norm(q, self.q_scale), offset)
            k = _rope(self._norm(k, self.k_scale), offset)
            if cache is not None:
                k, v = torch.cat((ck, k), -2), torch.cat((cv, v), -2)
            if self.cap == 0.0:
                out, peak = standard_attention(q, k, v, offset)
            else:
                out, peak = _causal_rows(q, k, v, offset, self.cap)
        return out, (k, v), peak


def added_parameters(heads, head_dim, layers):
    return 2 * heads * head_dim * layers


def cache_bytes(cache):
    return sum(t.numel() * t.element_size() for t in cache)


def pack_int8(x):
    """Reference symmetric per-tensor codec, not Nexus's production codec."""
    f = x.detach().float()
    scale = f.abs().amax().clamp_min(torch.finfo(torch.float32).tiny) / 127
    scale = scale.clamp_min(torch.finfo(torch.float32).tiny)
    return (f / scale).round().clamp(-127, 127).to(torch.int8), scale


def unpack_int8(q, scale):
    return q.float() * scale
