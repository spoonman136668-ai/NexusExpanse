"""Streaming sufficient-statistic ridge solve; no autograd or model hooks."""
import math

import torch
from torch import nn


class StreamingRidge:
    """Fit an existing linear map with fixed bias and protected anchor outputs.

    h: [..., d_in], y: [..., d_out] (targets include the existing bias).
    Statistics live on CPU by default; W0 is stored in [d_in, d_out] order.
    Caller must keep upstream representations frozen and align causal targets.
    """

    @torch.no_grad()
    def __init__(self, layer: nn.Linear, *, device="cpu"):
        if not isinstance(layer, nn.Linear) or not layer.weight.is_floating_point():
            raise TypeError("expected floating-point nn.Linear")
        self.layer = layer
        self.w0 = layer.weight.detach().T.to(device=device, dtype=torch.float64).clone()
        self.bias = (None if layer.bias is None else
                     layer.bias.detach().to(self.w0).clone())
        if not torch.isfinite(self.w0).all() or (self.bias is not None and not torch.isfinite(self.bias).all()):
            raise ValueError("nonfinite starting layer")
        d, o = self.w0.shape
        self.g = self.w0.new_zeros(d, d)
        self.a = torch.zeros_like(self.g)
        self.b = self.w0.new_zeros(d, o)
        self.rows = self.anchor_rows = 0

    def _matrix(self, x, width):
        if x.ndim < 2 or x.shape[-1] != width or not x.is_floating_point():
            raise ValueError("invalid feature/target shape or dtype")
        x = x.detach().to(self.w0).reshape(-1, width)
        if not x.shape[0] or not torch.isfinite(x).all():
            raise ValueError("empty or nonfinite batch")
        return x

    @torch.no_grad()
    def update(self, h, y):
        if h.shape[:-1] != y.shape[:-1]:
            raise ValueError("unaligned targets")
        h = self._matrix(h, self.w0.shape[0])
        y = self._matrix(y, self.w0.shape[1])
        if self.bias is not None:
            y = y - self.bias
        self.g.addmm_(h.T, h)
        self.b.addmm_(h.T, y)
        self.rows += h.shape[0]

    @torch.no_grad()
    def update_anchor(self, h):
        h = self._matrix(h, self.w0.shape[0])
        self.a.addmm_(h.T, h)
        self.anchor_rows += h.shape[0]

    @torch.no_grad()
    def solve(self, *, lambda_reg=1e-3, lambda_anchor=1.0):
        if (not math.isfinite(lambda_reg) or lambda_reg <= 0 or
                not math.isfinite(lambda_anchor) or lambda_anchor < 0):
            raise ValueError("require positive ridge and nonnegative anchor")
        if not self.rows or (lambda_anchor > 0 and not self.anchor_rows):
            raise ValueError("missing domain or protected anchor rows")
        lhs = self.g + lambda_anchor * self.a
        lhs.diagonal().add_(lambda_reg)
        rhs = self.b + lambda_anchor * (self.a @ self.w0)
        w = torch.linalg.solve(lhs, rhs)
        if not torch.isfinite(w).all():
            raise ValueError("nonfinite solution")
        return w

    @torch.no_grad()
    def apply(self, w):
        """Explicit in-place commit; no new parameters or inference hooks."""
        layer = self.layer
        if not torch.equal(layer.weight.T.to(self.w0), self.w0):
            raise RuntimeError("layer changed since statistics collection")
        if ((layer.bias is None) != (self.bias is None) or
                (self.bias is not None and not torch.equal(layer.bias.to(self.bias), self.bias))):
            raise RuntimeError("bias changed since statistics collection")
        if w.shape != self.w0.shape or not torch.isfinite(w).all():
            raise ValueError("invalid solved weight")
        candidate = w.T.to(layer.weight)
        if not torch.isfinite(candidate).all():
            raise ValueError("solution overflows layer dtype")
        layer.weight.copy_(candidate)


@torch.no_grad()
def pack_int8(weight):
    """Standalone symmetric per-output-row INT8 codec, not native export."""
    w = weight.detach().to(torch.float32)
    if w.ndim != 2 or not torch.isfinite(w).all():
        raise ValueError("expected finite matrix")
    scale = w.abs().amax(dim=1, keepdim=True) / 127
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return (w.div(scale).round().clamp(-127, 127).to(torch.int8), scale)


@torch.no_grad()
def unpack_int8(packed):
    q, scale = packed
    return q.float() * scale
