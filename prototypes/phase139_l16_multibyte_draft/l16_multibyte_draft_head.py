"""Phase 139 reference: raw-byte conditional drafting, batch size one.

A target session owns its existing cache. start/advance return final hidden
states and next-byte logits for each consumed byte; rewind truncates ALL cache
metadata. No draft-owned KV cache. See the falsification contract for limits.
"""
from dataclasses import dataclass
from typing import Protocol
import math
import torch
from torch import nn

VOCAB = 256
K = 3


class ConditionalDraft(nn.Module):
    def __init__(self, d: int, rank: int = 64, base_parameters: int = 122_000_000):
        super().__init__()
        if min(d, rank, base_parameters) <= 0 or 100 * rank * (d + K * VOCAB) > base_parameters:
            raise ValueError('draft exceeds 1% parameter budget or invalid dimensions')
        self.down = nn.Linear(d, rank, bias=False)
        self.heads = nn.ModuleList(nn.Linear(rank, VOCAB, bias=False) for _ in range(K))

    def predict(self, state, step):
        return self.heads[step](torch.tanh(self.down(state.detach())))

    def forward(self, hidden, preceding_embeddings):
        """Teacher forcing: [..., d], [..., 3, d] -> [..., 3, 256]."""
        state = hidden.detach()
        if preceding_embeddings.shape != (*state.shape[:-1], K, state.shape[-1]):
            raise ValueError('expected three preceding byte embeddings')
        logits = []
        for i in range(K):
            state = state + preceding_embeddings[..., i, :].detach()
            logits.append(self.predict(state, i))
        return torch.stack(logits, dim=-2)

    def pack_int8(self):
        """Symmetric per-output-row INT8; FP32 scales, no base tensors."""
        packed = {}
        for name, param in self.named_parameters():
            w = param.detach().float().cpu()
            if not torch.isfinite(w).all():
                raise ValueError('non-finite weight')
            peak = w.abs().amax(dim=1, keepdim=True)
            scale = torch.where(peak == 0, 1., peak / 127.)
            if not (scale > 0).all():
                raise ValueError('scale underflow')
            packed[name] = (torch.round(w / scale).clamp(-127, 127).to(torch.int8), scale)
        return packed

    @torch.no_grad()
    def load_int8(self, packed):
        params = dict(self.named_parameters())
        if set(packed) != set(params):
            raise ValueError('packed keys mismatch')
        decoded = {}
        for name, p in params.items():
            q, s = packed[name]
            if (q.dtype != torch.int8 or s.dtype != torch.float32 or q.shape != p.shape
                    or s.shape != (p.shape[0], 1) or (q == -128).any()
                    or not torch.isfinite(s).all() or not (s > 0).all()):
                raise ValueError('invalid packed weight')
            decoded[name] = q.float() * s
        for name, p in params.items():
            p.copy_(decoded[name])


class TargetSession(Protocol):
    length: int
    def start(self, prompt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
    def advance(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
    def rewind(self, length: int) -> None: ...
    def embed(self, ids: torch.Tensor) -> torch.Tensor: ...


@dataclass
class DecodeStats:
    passes: int = 0  # post-prefill target calls, including final consume
    proposed: int = 0  # includes discarded, untested suffixes
    tested: int = 0
    accepted: int = 0  # draft bytes only
    emitted: int = 0

    @property
    def acceptance(self):
        return self.accepted / self.proposed if self.proposed else 0.

    @property
    def bytes_per_pass(self):
        return self.emitted / self.passes if self.passes else 0.


def distribution(logits, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('positive finite sampling temperature required')
    if logits.shape != (VOCAB,):
        raise ValueError('expected 256 next-byte logits')
    p = torch.softmax(logits.double() / temperature, dim=-1)
    if not torch.isfinite(p).all():
        raise ValueError('invalid categorical distribution')
    return p


def sample(p, generator=None):
    return torch.multinomial(p, 1, generator=generator).squeeze(0)


def reject_or_accept(p, q, byte, generator=None):
    """Accept with min(1,p/q); otherwise draw normalized positive residual.

    p and q are the actual normalized categorical distributions used to draw.
    FP64 arithmetic limits rounding; exactness refers to the mathematical law.
    Returns (accepted, emitted byte). No epsilon smoothing or fallback to p.
    """
    if q[byte] <= 0:
        raise ValueError('proposal has zero probability')
    u = torch.rand((), device=p.device, dtype=p.dtype, generator=generator)
    if u < torch.minimum(p[byte] / q[byte], p.new_tensor(1.)):
        return True, byte
    residual = (p - q).clamp_min(0)
    mass = residual.sum()
    if not mass > 0:
        raise ArithmeticError('rejection with zero residual mass')
    return False, sample(residual / mass, generator)


@torch.no_grad()
def decode(target: TargetSession, prompt: torch.Tensor, count: int,
           draft: ConditionalDraft | None = None, *, temperature: float = 0.,
           generator=None):
    """Fixed-length generation. Greedy at temperature=0, otherwise sampling.

    Pending correction was sampled at the rejection point; the next block
    consumes it as its first byte (never resample). Cache contains exactly
    prompt + returned bytes at exit. No EOS/UTF-8 validity postprocessing.
    Target must provide equivalent conditional logits in block and single mode.
    """
    if (prompt.ndim != 1 or prompt.dtype != torch.long or not prompt.numel()
            or (prompt < 0).any() or (prompt >= VOCAB).any() or count < 0
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError('invalid prompt, count, or temperature')
    hs, ls = target.start(prompt)
    h, logits = hs[-1], ls[-1]
    output, pending, stats = [], None, DecodeStats()
    while len(output) < count:
        n = min(1 + (K if draft is not None else 0), count - len(output))
        first = pending if pending is not None else (
            sample(distribution(logits, temperature), generator) if temperature else logits.argmax())
        pending = None
        block, qs = [first], []
        state = h.detach()
        for i in range(n - 1):
            state = state + target.embed(block[-1]).detach()
            dlogits = draft.predict(state, i)
            if temperature:
                q = distribution(dlogits, temperature)
                qs.append(q)
                block.append(sample(q, generator))
            else:
                block.append(dlogits.argmax())
        ids = torch.stack(block)
        before = target.length
        try:
            hs, ls = target.advance(ids)
            if target.length != before + n:
                raise RuntimeError('target cache length mismatch')
            keep = 1
            stats.passes += 1
            stats.proposed += n - 1
            for j in range(1, n):
                stats.tested += 1
                if temperature:
                    ok, correction = reject_or_accept(distribution(ls[j-1], temperature),
                                                       qs[j-1], ids[j], generator)
                else:
                    correction = ls[j-1].argmax()
                    ok = bool(correction == ids[j])
                if not ok:
                    pending = correction
                    break
                keep += 1
                stats.accepted += 1
            if keep != n:
                target.rewind(before + keep)
            if target.length != before + keep:
                raise RuntimeError('target rewind length mismatch')
            h, logits = hs[keep-1], ls[keep-1]
        except Exception:
            target.rewind(before)
            raise
        output.extend(ids[:keep].unbind())
    stats.emitted = len(output)
    return (torch.stack(output) if output else prompt.new_empty(0)), stats
