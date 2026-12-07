"""Standalone raw-byte pointer mixture; no model, tokenizer or cache ownership."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

VOCAB = 256
BASE_PARAMETERS = 122_100_000


def copy_distribution(attention: torch.Tensor, byte_ids: torch.Tensor,
                      query_start: int = 0) -> torch.Tensor:
    """[B,Q,K] nonnegative attention weights -> [B,Q,256] FP32.

    Queries refer to absolute positions query_start..query_start+Q-1 in
    byte_ids [B,K]. Caller supplies existing aligned bytes and attention.
    Future positions are masked before aggregation, even if contaminated.
    Zero mass returns zeros; the gate then falls back to the LM.
    No cache is created, retained, or mutated.
    """
    if attention.ndim != 3 or byte_ids.ndim != 2:
        raise ValueError("expected attention [B,Q,K], byte_ids [B,K]")
    b, q, k = attention.shape
    if byte_ids.shape != (b, k) or q == 0 or k == 0:
        raise ValueError("invalid attention/byte alignment")
    if not isinstance(query_start, int) or query_start < 0 or query_start + q > k:
        raise ValueError("query positions outside supplied prefix")
    if byte_ids.dtype != torch.long or byte_ids.device != attention.device:
        raise ValueError("byte_ids must be int64 on attention device")
    if not attention.is_floating_point():
        raise ValueError("attention must be floating point")
    if torch.any((byte_ids < 0) | (byte_ids >= VOCAB)):
        raise ValueError("byte IDs must be in 0..255")
    visible = torch.arange(k, device=attention.device)[None, :] <= (
        query_start + torch.arange(q, device=attention.device)[:, None])
    weights = attention.float().masked_fill(~visible, 0.0)
    if not torch.isfinite(weights).all() or torch.any(weights < 0):
        raise ValueError("visible attention must be finite and nonnegative")
    # Scale before summing to avoid overflow for unnormalized weights.
    peak = weights.amax(dim=-1, keepdim=True)
    weights = weights / torch.where(peak > 0, peak, torch.ones_like(peak))
    out = weights.new_zeros(b, q, VOCAB)
    out.scatter_add_(-1, byte_ids[:, None, :].expand(b, q, k), weights)
    total = out.sum(dim=-1, keepdim=True)
    return out / torch.where(total > 0, total, torch.ones_like(total))


class PointerCopyGate(nn.Module):
    """Enabled returns normalized FP32 log-probabilities; off returns input logits.

    Do not softmax attention twice. Average existing heads upstream in FP32
    if necessary. No extra K/V tensors or persistent byte history are owned.
    The current query predicts the NEXT byte, not its own input byte.
    """
    def __init__(self, d_model: int):
        super().__init__()
        if not isinstance(d_model, int) or not 0 < d_model + 1 <= BASE_PARAMETERS // 1000 or d_model < 1:
            raise ValueError("gate exceeds parameter budget or invalid width")
        self.gate = nn.Linear(d_model, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def _gate_logits(self, hidden):
        # Explicit fixed-axis reduction, bypass ambient BF16 autocast for gate.
        return (hidden.float() * self.gate.weight.float()).sum(-1, keepdim=True) + self.gate.bias.float()

    def forward(self, lm_logits, hidden=None, attention=None, byte_ids=None,
                *, enabled=False, query_start=0):
        if not enabled:
            return lm_logits
        if lm_logits.ndim != 3 or lm_logits.shape[-1] != VOCAB:
            raise ValueError("expected [B,Q,256] LM logits")
        if hidden is None or attention is None or byte_ids is None:
            raise ValueError("enabled copy requires hidden, attention and bytes")
        if hidden.shape != (*lm_logits.shape[:2], self.gate.in_features):
            raise ValueError("hidden shape mismatch")
        if attention.shape[:2] != lm_logits.shape[:2]:
            raise ValueError("attention query shape mismatch")
        if not torch.isfinite(lm_logits).all() or not torch.isfinite(hidden).all():
            raise ValueError("nonfinite model inputs")
        copy = copy_distribution(attention, byte_ids, query_start)
        log_lm = F.log_softmax(lm_logits.float(), dim=-1)
        z = self._gate_logits(hidden)
        # Stable log-space mixture; absent bytes receive only LM probability.
        # clamp before log so zero copy mass has finite backward derivatives.
        log_copy = copy.clamp_min(torch.finfo(torch.float32).tiny).log()
        log_copy = log_copy.masked_fill(copy == 0, -torch.inf)
        mix = torch.logaddexp(F.logsigmoid(-z) + log_lm,
                              F.logsigmoid(z) + log_copy)
        return torch.where(copy.sum(-1, keepdim=True) > 0, mix, log_lm)

    @property
    def added_kv_bytes(self):
        return 0  # module owns no K/V state; integration must audit caller

    @torch.no_grad()
    def pack_int8(self):
        """Canonical symmetric int8 weights/bias with separate FP32 scales."""
        result = {}
        for name, p in (("weight", self.gate.weight), ("bias", self.gate.bias)):
            p = p.detach().cpu().float()
            if not torch.isfinite(p).all():
                raise ValueError("cannot pack nonfinite parameters")
            peak = p.abs().amax()
            # Power-of-two scales make dequantize/repack exact for canonical
            # finite payloads, unlike arbitrary peak/127 float scales.
            scale = (2.0 ** torch.ceil(torch.log2(peak.double() / 127))).float().clamp_min(torch.finfo(torch.float32).tiny) if peak > 0 else torch.tensor(1., dtype=torch.float32)
            q = (p / scale).round().clamp(-127, 127).to(torch.int8)
            if not q.any():
                scale = torch.tensor(1., dtype=torch.float32)
            if not torch.isfinite(q.float() * scale).all():
                raise ValueError("INT8 reconstruction would overflow")
            result[name] = q
            result[name + "_scale"] = scale.clone()
        return result

    @classmethod
    def from_int8(cls, packed):
        """Restore float inference weights; original packed values are lossy.

        Bit-exactness refers to canonical INT8 payload round-trip, not the
        original FP32 parameters or pre-quantization outputs.
        """
        if set(packed) != {"weight", "bias", "weight_scale", "bias_scale"}:
            raise ValueError("invalid INT8 fields")
        w, b = packed["weight"], packed["bias"]
        if w.ndim != 2 or w.shape[0] != 1 or b.shape != (1,):
            raise ValueError("invalid INT8 shape")
        for name in ("weight", "bias"):
            q, s = packed[name], packed[name + "_scale"]
            if q.dtype != torch.int8 or s.dtype != torch.float32 or s.ndim != 0 or not torch.isfinite(s) or s <= 0 or torch.any(q == -128):
                raise ValueError("invalid INT8 tensor or scale")
        obj = cls(w.shape[1])
        with torch.no_grad():
            obj.gate.weight.copy_(w.float() * packed["weight_scale"])
            obj.gate.bias.copy_(b.float() * packed["bias_scale"])
        rebuilt = obj.pack_int8()
        if any(not torch.equal(rebuilt[name], packed[name].cpu()) for name in rebuilt):
            raise ValueError("noncanonical INT8 payload")
        return obj
