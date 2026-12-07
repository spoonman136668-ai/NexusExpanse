"""Phase 106: additive, stateless role metadata for raw-byte embeddings.

Role IDs are trusted host metadata, never parsed from payload text. This module
is a conditioning feature, not an authorization or prompt-injection firewall.
"""
from enum import IntEnum
from typing import Mapping, Optional

import torch
from torch import Tensor, nn


class Role(IntEnum):
    SYSTEM = 0
    USER = 1
    ASSISTANT = 2
    TOOL_DATA = 3


class _ExactZeroAdd(torch.autograd.Function):
    """Preserve input bits for zero deltas, including signed zero.

    The backward is that of ordinary addition, including at initialization.
    A bare where(delta == 0, x, x + delta) would starve the zero table of
    gradients. The broadcast default USER row needs a reduction in backward.
    """

    @staticmethod
    def forward(ctx, x: Tensor, delta: Tensor) -> Tensor:
        ctx.delta_shape = delta.shape
        return torch.where(delta == 0, x, x + delta)

    @staticmethod
    def backward(ctx, grad: Tensor):
        return grad, grad.sum_to_size(ctx.delta_shape)


class RoleChannelEmbedding(nn.Module):
    """Add a four-row trainable table to already computed byte embeddings.

    Accepts [..., lower_dim] floating embeddings and aligned [...] long role
    IDs. No additional sequence positions, KV cache, or recurrent state.
    Omitted roles use USER for legacy callers; tool callers MUST tag explicitly.
    The disabled path returns the exact original tensor before validation.
    """

    def __init__(self, lower_dim: int = 768, *, enabled: bool = True,
                 device=None, dtype=None):
        super().__init__()
        if not isinstance(lower_dim, int) or lower_dim <= 0:
            raise ValueError("lower_dim must be a positive integer")
        self.lower_dim = lower_dim
        self.enabled = bool(enabled)
        self.role_embedding = nn.Embedding(4, lower_dim, device=device, dtype=dtype)
        nn.init.zeros_(self.role_embedding.weight)

    def forward(self, byte_embeddings: Tensor,
                role_ids: Optional[Tensor] = None) -> Tensor:
        if not self.enabled:
            return byte_embeddings
        x = byte_embeddings
        if x.ndim < 1 or x.shape[-1] != self.lower_dim or not x.is_floating_point():
            raise ValueError("expected floating embeddings [..., lower_dim]")
        weight = self.role_embedding.weight
        if x.device != weight.device:
            raise ValueError("embedding and role table must share device")
        if role_ids is None:
            delta = weight[int(Role.USER)]
        else:
            if role_ids.dtype != torch.long:
                raise TypeError("role_ids must have dtype torch.long")
            if role_ids.shape != x.shape[:-1] or role_ids.device != x.device:
                raise ValueError("role_ids must match byte positions and device")
            # Intentional fail-closed validation; on CUDA this can synchronize.
            if torch.any((role_ids < 0) | (role_ids > 3)).item():
                raise ValueError("role_ids must lie in [0, 3]")
            delta = self.role_embedding(role_ids)
        return _ExactZeroAdd.apply(x, delta.to(dtype=x.dtype))

    @torch.no_grad()
    def pack_int8(self) -> dict[str, Tensor]:
        """Canonical per-row symmetric INT8 snapshot on CPU.

        Dyadic scales (2**exponent) make dequantize/repack exactly stable in
        float32, unlike arbitrary rounded scales. Zero rows use exponent 0.
        No clipping of representable weights; reject nonfinite/overflow values.
        Quantization is lossy relative to the original floating weights.
        """
        w = self.role_embedding.weight.detach().to(device="cpu", dtype=torch.float64)
        if not torch.isfinite(w).all():
            raise ValueError("cannot quantize nonfinite weights")
        maximum = w.abs().amax(dim=1)
        mantissa, exponent = torch.frexp(maximum / 127.0)
        exponent = (exponent - (mantissa == 0.5).to(exponent.dtype)).clamp(min=-126)
        exponent = torch.where(maximum == 0, 0, exponent)
        if torch.any(exponent > 122):
            raise ValueError("weights exceed supported float32 INT8 range")
        scale = torch.ldexp(torch.ones_like(maximum), exponent)
        rounded = torch.round(w / scale[:, None])
        if torch.any(rounded.abs() > 127):
            raise ValueError("INT8 quantization overflow")
        codes = rounded.to(torch.int8)
        exponent = torch.where(codes.abs().amax(dim=1) == 0, 0, exponent)
        if not torch.isfinite(torch.ldexp(codes.double(), exponent[:, None]).float()).all():
            raise ValueError("dequantization would overflow float32")
        return {"codes": codes.contiguous(), "exponents": exponent.to(torch.int16).contiguous()}

    @classmethod
    @torch.no_grad()
    def from_int8(cls, payload: Mapping[str, Tensor], *, enabled: bool = True,
                  device=None) -> "RoleChannelEmbedding":
        """Validate a canonical snapshot and reconstruct a float32 role table."""
        if set(payload) != {"codes", "exponents"}:
            raise ValueError("invalid INT8 payload fields")
        q, e = payload["codes"], payload["exponents"]
        if (q.dtype != torch.int8 or q.ndim != 2 or q.shape[0] != 4
                or q.shape[1] < 1 or e.dtype != torch.int16 or e.shape != (4,)):
            raise ValueError("invalid INT8 payload shape or dtype")
        q, e = q.detach().cpu(), e.detach().cpu()
        if torch.any(q == -128) or torch.any((e < -126) | (e > 122)):
            raise ValueError("invalid INT8 code or exponent")
        w = torch.ldexp(q.double(), e.int()[:, None]).float()
        if not torch.isfinite(w).all():
            raise ValueError("nonfinite dequantized role table")
        model = cls(q.shape[1], enabled=enabled, device=device, dtype=torch.float32)
        model.role_embedding.weight.copy_(w.to(model.role_embedding.weight.device))
        repacked = model.pack_int8()
        if not torch.equal(repacked["codes"], q) or not torch.equal(repacked["exponents"], e):
            raise ValueError("noncanonical INT8 payload")
        return model
