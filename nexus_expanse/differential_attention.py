"""Parameter-matched differential context for upper boundary heads only."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class DifferentialAttention(nn.Module):
    def __init__(self, heads, head_dim, layer_idx):
        super().__init__()
        if head_dim % 4:
            raise ValueError('differential attention requires head_dim divisible by four')
        self.half_dim = head_dim // 2
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
        for name in ('lambda_q1', 'lambda_k1', 'lambda_q2', 'lambda_k2'):
            self.register_parameter(name, nn.Parameter(torch.randn(self.half_dim) * 0.1))
        self.rms_weight = nn.Parameter(torch.ones(heads, head_dim))

    def coefficient(self):
        first = (self.lambda_q1.float() * self.lambda_k1.float()).sum().exp()
        second = (self.lambda_q2.float() * self.lambda_k2.float()).sum().exp()
        return first - second + self.lambda_init

    def rotary(self, tensor, positions):
        # Separate RoPE in each Q/K half, indexed by absolute raw-byte position.
        inverse = torch.exp(torch.arange(0, self.half_dim, 2, device=tensor.device,
                                         dtype=torch.float32) * (-math.log(10000.0) / self.half_dim))
        angles = positions.float()[:, None, :, None] * inverse
        cos, sin = angles.cos().to(tensor.dtype), angles.sin().to(tensor.dtype)
        halves = []
        for half in tensor.chunk(2, dim=-1):
            even, odd = half[..., 0::2], half[..., 1::2]
            halves.append(torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2))
        return torch.cat(halves, -1)

    def forward(self, q, k, v, *, causal=False, exclusion_mask=None, dropout_p=0.0):
        q1, q2 = q.chunk(2, -1)
        k1, k2 = k.chunk(2, -1)
        options = {} if exclusion_mask is None else dict(attn_mask=~exclusion_mask)
        first = F.scaled_dot_product_attention(q1, k1, v, is_causal=causal, dropout_p=dropout_p, **options)
        second = F.scaled_dot_product_attention(q2, k2, v, is_causal=causal, dropout_p=dropout_p, **options)
        difference = first - self.coefficient().to(first.dtype) * second
        normalized = difference.float() * torch.rsqrt(difference.float().square().mean(-1, keepdim=True) + 1e-5)
        return (normalized.to(difference.dtype) * self.rms_weight.to(difference.dtype)[None, :, None, :]
                * (1.0 - self.lambda_init))
