"""Standalone raw-byte CAD. Adapter owns cache format, positions and context limits."""
from __future__ import annotations

import math
from typing import Protocol, Any
import torch
from torch import Tensor


class ByteModel(Protocol):
    training: bool

    def prefill(self, data: bytes) -> tuple[Tensor, Any]:
        """Return next-byte logits [256] and a new independent cache."""
        ...

    def advance(self, data: bytes, cache: Any) -> tuple[Tensor, Any]:
        """Consume new bytes only; return next-byte logits and updated cache."""
        ...


def _validate_alpha(alpha: float, plausibility: float | None) -> None:
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError('alpha must be finite and nonnegative')
    if plausibility is not None and not (0 < plausibility <= 1):
        raise ValueError('plausibility must be in (0, 1] or None')


def _logits(x: Tensor) -> Tensor:
    if x.shape != (256,) or not x.is_floating_point():
        raise ValueError('expected floating next-byte logits of shape [256]')
    return x


def _work(x: Tensor) -> Tensor:
    return x if x.dtype == torch.float64 else x.float()


@torch.inference_mode()
def contrastive_logits(ctx: Tensor, prior: Tensor | None, alpha: float = 0.5,
                       plausibility: float | None = 0.1) -> Tensor:
    """Relative-probability mask: p_ctx(b) >= plausibility * max p_ctx.

    Enabled path returns FP32 (FP64 for double); flag-off returns original tensor.
    Reject nonfinite input/output rather than silently sampling corrupt scores.
    """
    _validate_alpha(alpha, plausibility)
    _logits(ctx)
    if alpha == 0:
        return ctx
    if prior is None:
        raise ValueError('prior logits required when CAD is enabled')
    _logits(prior)
    if ctx.device != prior.device:
        raise ValueError('streams must share a device')
    c, p = _work(ctx), _work(prior)
    if not bool(torch.isfinite(c).all() & torch.isfinite(p).all()):
        raise ValueError('nonfinite stream logits')
    # Mask BEFORE contrast; masked bytes never participate in arithmetic.
    keep = (c >= c.max() + math.log(plausibility)) if plausibility is not None else torch.ones_like(c, dtype=torch.bool)
    # Avoid device synchronization from variable-length boolean indexing.
    safe_c = torch.where(keep, c, 0.)
    safe_p = torch.where(keep, p, 0.)
    score = safe_c + alpha * (safe_c - safe_p)
    if not bool(torch.isfinite(score).all()):
        raise ValueError('contrast overflow')
    return score.masked_fill(~keep, -torch.inf)


@torch.inference_mode()
def raw_entropy(logits: Tensor) -> float:
    x = _work(_logits(logits))
    if not bool(torch.isfinite(x).all()):
        raise ValueError('nonfinite entropy input')
    # xlogy handles zero probability without 0 * -inf.
    p = x.softmax(-1)
    return float(-torch.special.xlogy(p, p).sum())


class CADSession:
    """Single-sequence incremental decoding; no model parameters are created.

    Adapter must be deterministic/eval, cache-independent, and support arbitrary
    nonempty byte chunks. A lazy prior replays only bytes already emitted. No
    future bytes are visible. Do not reuse a session across requests.
    """

    @torch.inference_mode()
    def __init__(self, model: ByteModel, context: bytes, query: bytes, *,
                 alpha: float = 0.5, plausibility: float | None = 0.1,
                 entropy_threshold: float | None = None,
                 entropy_fn=raw_entropy, boundary_bytes: bytes = b''):
        _validate_alpha(alpha, plausibility)
        if not isinstance(context, bytes) or not isinstance(query, bytes) or not query:
            raise ValueError('context/query must be bytes; query must be nonempty')
        if not isinstance(boundary_bytes, bytes):
            raise ValueError('boundary_bytes must be bytes')
        if entropy_threshold is not None and (not math.isfinite(entropy_threshold) or entropy_threshold < 0):
            raise ValueError('entropy threshold must be finite and nonnegative')
        if model.training:
            raise ValueError('model must already be in eval mode')
        self.model, self.query = model, query
        self.alpha = alpha if context else 0.0  # identical prompts: no contrast needed
        self.plausibility, self.entropy_threshold = plausibility, entropy_threshold
        self.entropy_fn, self.boundary_bytes = entropy_fn, boundary_bytes
        self.last_byte = query[-1]
        self.ctx, self.ctx_cache = model.prefill(context + query)
        self.ctx = _logits(self.ctx)
        self.prior, self.prior_cache = None, None
        self.pending = bytearray()
        self.context_calls, self.prior_calls, self.active_steps = 1, 0, 0
        self.donor_forward_calls = 0

    @torch.inference_mode()
    def scores(self) -> Tensor:
        if self.alpha == 0:
            return self.ctx
        if self.entropy_threshold is not None and self.last_byte not in self.boundary_bytes:
            h = float(self.entropy_fn(self.ctx))
            if not math.isfinite(h) or h < 0:
                raise ValueError('invalid entropy')
            if h < self.entropy_threshold:
                return self.ctx
        if self.prior is None:
            self.prior, self.prior_cache = self.model.prefill(self.query + bytes(self.pending))
            self.prior_calls += 1
        elif self.pending:
            self.prior, self.prior_cache = self.model.advance(bytes(self.pending), self.prior_cache)
            self.prior_calls += 1
        self.pending.clear()
        self.active_steps += 1
        return contrastive_logits(self.ctx, self.prior, self.alpha, self.plausibility)

    @torch.inference_mode()
    def append(self, byte: int) -> None:
        if not isinstance(byte, int) or not 0 <= byte <= 255:
            raise ValueError('expected raw byte integer')
        b = bytes([byte])
        self.ctx, self.ctx_cache = self.model.advance(b, self.ctx_cache)
        self.ctx = _logits(self.ctx)
        self.context_calls += 1
        if self.alpha:
            self.pending.extend(b)
        self.last_byte = byte


@torch.inference_mode()
def generate(model: ByteModel, context: bytes, query: bytes, max_new_bytes: int,
             **kwargs) -> bytes:
    """Greedy fixed-length generation, no tokenizer or implicit stop byte."""
    if not isinstance(max_new_bytes, int) or max_new_bytes < 0:
        raise ValueError('max_new_bytes must be a nonnegative integer')
    if max_new_bytes == 0:
        return b''
    session = CADSession(model, context, query, **kwargs)
    out = bytearray()
    for i in range(max_new_bytes):
        b = int(session.scores().argmax())
        out.append(b)
        if i + 1 < max_new_bytes:
            session.append(b)
    return bytes(out)
