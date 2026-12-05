"""Linear-time local byte mixing for boundary-only attention."""

import torch
from torch import nn
from torch.nn import functional as F


class LocalByteBlock(nn.Module):
    """A causal depthwise filter followed by a gated pointwise residual."""

    def __init__(self, width, kernel):
        super().__init__()
        inner = max(1, width // 2)
        self.kernel = kernel
        self.norm = nn.RMSNorm(width)
        self.conv = nn.Conv1d(width, width, kernel, groups=width)
        self.mix = nn.Linear(width, 2 * inner, bias=False)
        self.out = nn.Linear(inner, width, bias=False)

    def _residual(self, hidden, local):
        gate, value = self.mix(local).chunk(2, dim=-1)
        return hidden + self.out(F.silu(gate) * value)

    def forward(self, hidden):
        local = self.norm(hidden).transpose(1, 2)
        local = self.conv(F.pad(local, (self.kernel - 1, 0))).transpose(1, 2)
        return self._residual(hidden, local)

    def step(self, hidden, ring, position):
        # The ring stores normalized vectors, with zero history before byte zero.
        current = self.norm(hidden)
        if ring.shape[0]:
            slot = position % ring.shape[0]
            window = torch.cat((ring[slot:], ring[:slot], current))
            ring[slot].copy_(current[0])
        else:
            window = current
        local = (window.T * self.conv.weight[:, 0]).sum(dim=-1) + self.conv.bias
        return self._residual(hidden, local[None])
