"""Phase 101 reference attention on projected Q/K/V [B,H,T,D]. No Nexus imports."""
import math
import struct
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Config:
    head_dim: int
    sinks: int = 0
    yarn_scale: float = 1.0
    yarn_orig_ctx: int = 2048
    theta: float = 10000.0
    window: int | None = None

    def __post_init__(self):
        if self.head_dim < 2 or self.head_dim % 2 or self.sinks not in (0, 4):
            raise ValueError('even head dimension and zero or four sinks required')
        if not math.isfinite(self.yarn_scale) or self.yarn_scale < 1:
            raise ValueError('invalid YaRN scale')
        if self.yarn_orig_ctx < 1 or not math.isfinite(self.theta) or self.theta <= 1:
            raise ValueError('invalid RoPE configuration')
        if self.window is not None and self.window < 1:
            raise ValueError('invalid window')


def add_cli_flags(parser):
    parser.add_argument('--attention-sinks', action='store_true')
    parser.add_argument('--yarn-scale', type=float, default=1.0)
    parser.add_argument('--yarn-orig-ctx', type=int, default=2048)
    return parser


def sink_budget(head_dims, base_params=122_100_000):
    """One shared K/V bank per layer, not one bank per KV head."""
    count = 8 * sum(head_dims)
    if count > base_params * 0.0005:
        raise ValueError('sink parameter cap exceeded')
    return count


def frequencies(cfg, device):
    j = torch.arange(cfg.head_dim // 2, device=device, dtype=torch.float32)
    inv = cfg.theta ** (-2 * j / cfg.head_dim)
    if cfg.yarn_scale == 1:
        return inv
    def boundary(beta):
        return cfg.head_dim * math.log(cfg.yarn_orig_ctx / (2 * math.pi * beta)) / (2 * math.log(cfg.theta))
    lo = max(0, math.floor(boundary(32)))
    hi = min(cfg.head_dim // 2 - 1, math.ceil(boundary(1)))
    ramp = ((j - lo) / max(hi - lo, 0.001)).clamp(0, 1)
    return inv * (1 - ramp) + inv / cfg.yarn_scale * ramp


def rotate(x, positions, cfg):
    angle = positions.float()[:, None] * frequencies(cfg, x.device)[None, :]
    c, s = angle.cos(), angle.sin()
    a, b = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack((a*c-b*s, a*s+b*c), -1).flatten(-2).to(x.dtype)


@dataclass(frozen=True)
class Cache:
    k: torch.Tensor
    v: torch.Tensor
    positions: torch.Tensor
    next_pos: int
    config: Config

    def evict_before(self, first):
        """Explicit gist/window eviction; absolute position counter never resets."""
        return self.retain(self.positions >= first)

    def retain(self, keep):
        if keep.dtype != torch.bool or keep.shape != self.positions.shape or keep.device != self.positions.device:
            raise ValueError('invalid retention mask')
        return Cache(self.k[:, :, keep], self.v[:, :, keep], self.positions[keep], self.next_pos, self.config)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.sinks:
            self.sink_k = nn.Parameter(torch.empty(4, config.head_dim))
            nn.init.normal_(self.sink_k, std=0.02)
            self.sink_v = nn.Parameter(torch.zeros(4, config.head_dim))

    def forward(self, q, k, v, cache=None):
        """Causal row reference. Chunk and streaming use identical reduction shapes.

        Q heads may outnumber KV heads (GQA); sinks are broadcast across heads.
        Cache contains only real rotated keys, values, and absolute positions.
        """
        cfg = self.config
        if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
            raise ValueError('expected projected Q/K/V')
        b, h, t, d = q.shape
        if not t or not k.shape[1] or h % k.shape[1] or k.shape[0] != b or k.shape[2:] != (t, d) or d != cfg.head_dim:
            raise ValueError('incompatible Q/K/V shapes')
        if q.device != k.device or q.device != v.device or q.dtype != k.dtype or q.dtype != v.dtype or not q.is_floating_point():
            raise ValueError('incompatible dtype/device')
        start = 0 if cache is None else cache.next_pos
        if cache is not None and cache.config != cfg:
            raise ValueError('cannot change RoPE/window configuration on a live cache')
        pos = torch.arange(start, start+t, device=q.device)
        q, k = rotate(q, pos, cfg), rotate(k, pos, cfg)
        if cache is not None:
            k = torch.cat((cache.k, k), 2)
            v = torch.cat((cache.v, v), 2)
            pos = torch.cat((cache.positions, pos))
        old = pos.numel()-t
        repeat = h // k.shape[1]
        temperature = (1 + 0.1 * math.log(cfg.yarn_scale)) ** 2 / math.sqrt(d)
        rows = []
        for i in range(t):
            end = old+i+1
            lower = 0 if cfg.window is None else int(torch.searchsorted(pos[:end], start+i-cfg.window+1))
            kk = k[:, :, lower:end].repeat_interleave(repeat, 1)
            vv = v[:, :, lower:end].repeat_interleave(repeat, 1)
            if cfg.sinks:
                sk = self.sink_k.to(q.dtype)[None,None].expand(b,h,-1,-1)
                sv = self.sink_v.to(q.dtype)[None,None].expand(b,h,-1,-1)
                kk, vv = torch.cat((sk,kk),2), torch.cat((sv,vv),2)
            scores = (q[:,:,i:i+1].float()*kk.float()).sum(-1)*temperature
            rows.append((scores.softmax(-1)[...,None]*vv.float()).sum(-2).to(q.dtype))
        result = Cache(k, v, pos, start+t, cfg)
        if cfg.window is not None:
            result = result.evict_before(start+t-cfg.window)
        return torch.stack(rows, 2), result


def dispatch(baseline, feature, q, k, v, cache=None):
    """Exact flag-off bypass, including original cache type and backend."""
    if feature.config.sinks == 0 and feature.config.yarn_scale == 1:
        return baseline(q, k, v, cache)
    return feature(q, k, v, cache)


def pack_sinks(layer):
    """Canonical little-endian INT8 bank; power-of-two per-tensor scales."""
    data = bytearray(b'P101' + struct.pack('<II', layer.config.sinks, layer.config.head_dim))
    if layer.config.sinks:
        for p in (layer.sink_k, layer.sink_v):
            x = p.detach().cpu().float()
            m = float(x.abs().max())
            if not math.isfinite(m):
                raise ValueError('nonfinite sink')
            scale = 1.0 if m == 0 else 2.0 ** max(-126, math.ceil(math.log2(m/127)))
            q = (x/scale).round().clamp(-127,127).to(torch.int8).flatten().tolist()
            if not any(q):
                scale = 1.0
            if max(abs(z) for z in q)*scale > torch.finfo(torch.float32).max:
                raise ValueError('sink outside representable INT8 range')
            data += struct.pack('<f' + 'b'*len(q), scale, *q)
    return bytes(data)


@torch.no_grad()
def unpack_sinks(layer, data):
    s, d = layer.config.sinks, layer.config.head_dim
    if len(data) != 12 + (2*(4+s*d) if s else 0) or data[:12] != b'P101'+struct.pack('<II',s,d):
        raise ValueError('invalid bank format')
    decoded = []
    offset = 12
    for _ in range(2 if s else 0):
        scale, *q = struct.unpack_from('<f'+'b'*(s*d), data, offset)
        if not math.isfinite(scale) or scale <= 0 or -128 in q:
            raise ValueError('invalid INT8 scale or value')
        decoded.append(torch.tensor(q, dtype=torch.float32).reshape(s,d)*scale)
        offset += 4+s*d
    if any(not torch.isfinite(x).all() for x in decoded):
        raise ValueError('nonfinite decoded bank')
    for p, x in zip(layer.parameters(), decoded):
        p.copy_(x.to(p))
