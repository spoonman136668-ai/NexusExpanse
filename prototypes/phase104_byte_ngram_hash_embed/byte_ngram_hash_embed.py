"""Standalone causal byte n-gram residual; no tokenizer or attention/KV API."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class RollingState(NamedTuple):
    history: torch.Tensor  # [B, 3], uint8; oldest to newest
    count: torch.Tensor  # [B], uint8; valid suffix length, capped at 3


def _hash(parts, table_size):
    # FNV-1a on symbols 0..256 (256 is SOS, not a real byte), then avalanche.
    # Mask after each multiply; signed int64 intermediates cannot overflow.
    h = torch.full_like(parts[0], 2166136261)
    for p in parts:
        h = ((h ^ p) * 16777619) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return (h ^ (h >> 16)) % table_size


class ByteNGramHashEmbed(nn.Module):
    """Add three independent table rows to caller-owned byte embeddings.

    Inputs are validated byte IDs (uint8 or long, range 0..255). No host sync
    for value validation in the hot path. Off mode returns the original tensor;
    switching on mid-stream requires rebuilding the state from the prefix.
    """

    def __init__(self, dim=768, table_size=4096, alpha=1.0, *, packed=False):
        super().__init__()
        if dim < 1 or table_size < 1:
            raise ValueError('positive dim and table_size required')
        self.dim, self.table_size, self.packed = dim, table_size, packed
        shape = (3, table_size, dim)
        if packed:
            self.register_buffer('qweight', torch.zeros(shape, dtype=torch.int8))
            self.register_buffer('scales', torch.ones(shape[:2] + (1,), dtype=torch.float32))
            self.register_buffer('alpha', torch.tensor(float(alpha), dtype=torch.float32))
        else:
            self.weight = nn.Parameter(torch.empty(shape))
            nn.init.normal_(self.weight, std=0.02)
            self.alpha = nn.Parameter(torch.tensor(float(alpha)))

    def indices(self, ids):
        if ids.ndim != 2 or ids.dtype not in (torch.uint8, torch.long):
            raise ValueError('expected [B,T] uint8 or long byte IDs')
        x = F.pad(ids.long(), (3, 0), value=256)
        t = ids.shape[1]
        lanes = tuple(x[:, i:i+t] for i in range(4))
        return tuple(_hash(lanes[-n:], self.table_size) for n in (2, 3, 4))

    def _combine(self, base, indices):
        rows = []
        for i, idx in enumerate(indices):
            if self.packed:
                row = self.qweight[i][idx].float() * self.scales[i][idx]
            else:
                row = F.embedding(idx, self.weight[i])
            rows.append(row.to(base.dtype))
        return base + self.alpha.to(base.dtype) * ((rows[0] + rows[1]) + rows[2])

    def forward(self, ids, base, *, enabled=True):
        if not enabled:
            return base
        if base.shape != (*ids.shape, self.dim):
            raise ValueError('base shape must be [B,T,dim]')
        return self._combine(base, self.indices(ids))

    @staticmethod
    def initial_state(batch_size, device=None):
        return RollingState(torch.zeros((batch_size, 3), dtype=torch.uint8, device=device),
                            torch.zeros(batch_size, dtype=torch.uint8, device=device))

    def step(self, ids, base, state, *, enabled=True):
        if not enabled:
            return base, state
        if ids.ndim != 1 or ids.dtype not in (torch.uint8, torch.long):
            raise ValueError('expected [B] uint8 or long byte IDs')
        if base.shape != (ids.shape[0], self.dim):
            raise ValueError('base shape must be [B,dim]')
        lanes = tuple(torch.where(state.count >= 3-i, state.history[:, i].long(), 256)
                      for i in range(3)) + (ids.long(),)
        indices = tuple(_hash(lanes[-n:], self.table_size) for n in (2, 3, 4))
        next_state = RollingState(torch.cat((state.history[:, 1:], ids.to(torch.uint8)[:, None]), dim=1),
                                  (state.count + 1).clamp(max=3))
        return self._combine(base, indices), next_state

    @torch.no_grad()
    def export_int8(self):
        """Canonical CPU payload. Packed input is copied, never requantized."""
        if self.packed:
            q, scales = self.qweight, self.scales
        else:
            w = self.weight.detach().float().cpu()
            if not torch.isfinite(w).all() or not torch.isfinite(self.alpha):
                raise ValueError('nonfinite weights or scale')
            scales = w.abs().amax(dim=-1, keepdim=True) / 127.0
            scales = torch.where(scales > 0, scales, torch.ones_like(scales))
            q = (w / scales).round().clamp(-127, 127).to(torch.int8)
        return {'version': 1, 'dim': self.dim, 'table_size': self.table_size,
                'qweight': q.detach().cpu().clone(), 'scales': scales.detach().cpu().clone(),
                'alpha': self.alpha.detach().float().cpu().clone()}

    @classmethod
    def from_int8(cls, payload):
        if payload['version'] != 1:
            raise ValueError('unsupported payload version')
        obj = cls(payload['dim'], payload['table_size'], packed=True)
        for name in ('qweight', 'scales', 'alpha'):
            src, dst = payload[name], getattr(obj, name)
            if src.shape != dst.shape or src.dtype != dst.dtype:
                raise ValueError(f'invalid {name} shape or dtype')
            if name != 'qweight' and not torch.isfinite(src).all():
                raise ValueError(f'nonfinite {name}')
            dst.copy_(src)
        if not (obj.scales > 0).all() or (obj.qweight == -128).any():
            raise ValueError('invalid symmetric INT8 payload')
        return obj
