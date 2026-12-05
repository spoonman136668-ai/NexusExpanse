"""Training-only selection by causal, per-block mean next-byte loss."""

from dataclasses import dataclass
from fractions import Fraction

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Goldilocks:
    pool_mult: int = 1
    low_pct: float = 0.40
    high_pct: float = 0.90

    def __post_init__(self):
        if type(self.pool_mult) is not int or self.pool_mult < 1:
            raise ValueError("Goldilocks pool multiplier must be a positive integer")
        if not 0 <= self.low_pct < self.high_pct <= 1:
            raise ValueError("Goldilocks percentiles must satisfy 0 <= low < high <= 1")

    def band(self, blocks):
        candidates = blocks * self.pool_mult
        first = int(Fraction(str(self.low_pct)) * candidates)
        stop = int(Fraction(str(self.high_pct)) * candidates)
        if stop - first < blocks:
            raise ValueError("Goldilocks band contains fewer blocks than the requested batch")
        start = first + (stop - first - blocks) // 2
        return slice(start, start + blocks)

    def select(self, scores, groups):
        """Select a stable band per group and return rows in their original order."""
        if scores.ndim != 1 or len(scores) != sum(groups) * self.pool_mult:
            raise ValueError("Goldilocks scores do not match the candidate pool")
        choices, offset = [], 0
        for blocks in groups:
            end = offset + blocks * self.pool_mult
            order = scores[offset:end].argsort(stable=True)
            choices.append(order[self.band(blocks)].sort().values + offset)
            offset = end
        return torch.cat(choices)

    @torch.no_grad()
    def score(self, model, batch, keep, *, bf16=False):
        if self.pool_mult == 1 or not model.training:
            raise ValueError("Goldilocks scoring requires enabled training")
        count = keep.sum(dim=1)
        if not bool((count > 0).all()):
            raise ValueError("Goldilocks blocks must contain at least one target byte")
        # Keep causal training geometry for batched boundary attention, with no
        # graph, optimizer update, or evaluation-stream state during selection.
        with torch.autocast(batch.device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model.forward_neural(batch[:, :-1])[0]
        losses = F.cross_entropy(logits.float().transpose(1, 2), batch[:, 1:], reduction="none")
        scores = (losses * keep).sum(dim=1) / count
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("nonfinite Goldilocks block loss")
        return scores
