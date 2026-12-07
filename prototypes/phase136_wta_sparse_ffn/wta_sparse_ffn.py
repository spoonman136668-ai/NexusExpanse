"""Per-position WTA on raw-byte model FFNs; no added parameters or cache."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class WTAFFN(nn.Module):
    """Use existing up/down Linear modules. GELU by default; signed score = abs(h).

    Optional bias is externally updated between optimizer steps, never in forward.
    Dense down projection is default; gathered path is a reference, not a fast kernel.
    """
    def __init__(self, up, down, topk_frac=1.0, *, activation=None,
                 homeostasis=False, gathered=False):
        super().__init__()
        if not math.isfinite(topk_frac) or not 0 < topk_frac <= 1:
            raise ValueError('topk_frac must be in (0, 1]')
        if up.out_features != down.in_features:
            raise ValueError('incompatible projections')
        self.up, self.down = up, down
        self.activation = nn.GELU() if activation is None else activation
        self.topk_frac = float(topk_frac)
        self.k = max(1, int(topk_frac * up.out_features))
        self.gathered = gathered
        self.register_buffer('usage_bias', torch.zeros(up.out_features, device=up.weight.device)
                             if homeostasis else None)

    def winners(self, h):
        if self.topk_frac == 1.0:
            return torch.ones_like(h, dtype=torch.bool)
        score = h.detach().abs().float() if h.dtype in (torch.float16, torch.bfloat16) else h.detach().abs()
        if self.usage_bias is not None:
            score = score + self.usage_bias.to(score.dtype)
        # Stable sort provides a deterministic lowest-index tie break.
        idx = torch.argsort(score, dim=-1, descending=True, stable=True)[..., :self.k]
        return torch.zeros_like(h, dtype=torch.bool).scatter_(-1, idx, True)

    def forward(self, x, *, return_mask=False):
        h = self.activation(self.up(x))
        if self.topk_frac == 1.0:
            y = self.down(h)
            return (y, torch.ones_like(h, dtype=torch.bool)) if return_mask else y
        mask = self.winners(h)
        masked = h.masked_fill(~mask, 0)
        if self.gathered:
            # Sorted mask gives exactly k indices per position, even if h is zero.
            idx = torch.argsort(mask.to(torch.int8), dim=-1, descending=True, stable=True)[..., :self.k]
            values = masked.gather(-1, idx)
            # [positions, k, out]; materializes weights and can be slower than dense.
            weights = self.down.weight.T[idx]
            y = (values.unsqueeze(-1) * weights).sum(-2)
            if self.down.bias is not None:
                y = y + self.down.bias
        else:
            y = self.down(masked)
        return (y, mask) if return_mask else y

    @torch.no_grad()
    def update_homeostasis(self, mask, *, rate=0.01, cap=0.5):
        """Call only after a completed training step; never during streaming/eval."""
        if self.usage_bias is None or not self.training or self.topk_frac == 1.0:
            return
        if not math.isfinite(rate) or not math.isfinite(cap) or rate < 0 or cap < 0:
            raise ValueError('invalid homeostasis rate/cap')
        if mask.dtype != torch.bool or mask.shape[-1] != self.up.out_features or not mask.numel():
            raise ValueError('invalid winner mask')
        if not torch.all(mask.sum(-1) == self.k):
            raise ValueError('wrong winner count')
        usage = mask.reshape(-1, mask.shape[-1]).float().mean(0)
        self.usage_bias.add_(rate * (self.k / self.up.out_features - usage)).clamp_(-cap, cap)


def projection_flops(d_in, d_hidden, d_out, k):
    """Forward multiply-add counts (2 FLOPs); excludes activation/selection/memory."""
    if min(d_in, d_hidden, d_out, k) < 1 or k > d_hidden:
        raise ValueError('invalid dimensions')
    dense = 2 * d_hidden * (d_in + d_out)
    gathered = 2 * (d_in * d_hidden + k * d_out)
    return {'dense': dense, 'masked_dense': dense, 'gathered': gathered,
            'gathered_savings': 1 - gathered / dense}
