"""Causal repeated queries into immutable first-pass attention memory."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class LoopedDepth(nn.Module):
    def __init__(self, dim, start, end, fraction):
        super().__init__()
        self.start, self.end, self.fraction = start, end, fraction
        self.loop_step_embed = nn.Parameter(torch.zeros(dim))
        self.loop_alpha = nn.Parameter(torch.tensor(-3.0))
        with torch.random.fork_rng(devices=[]):
            self.think_gate = nn.Linear(dim, 1)
        nn.init.zeros_(self.think_gate.weight)
        nn.init.zeros_(self.think_gate.bias)

    def forward(self, model, hidden, memories):
        probability = self.think_gate(model.out_norm(hidden)).sigmoid()
        # A causal cumulative rank selects difficult positions without suffix peeking.
        score = probability.detach().squeeze(-1)
        ranks = (score.unsqueeze(-1) >= score.unsqueeze(-2)).tril().sum(-1)
        count = torch.arange(1, score.shape[-1] + 1, device=score.device)
        selected = ranks >= (1 - self.fraction) * count
        if self.fraction == 0:
            selected = torch.zeros_like(selected)
        gate = selected[..., None].to(hidden.dtype) * (1 + probability - probability.detach())
        refined = hidden + self.loop_step_embed
        for index in range(self.start, self.end):
            layer = model.layers[index]
            attn = layer.attn
            width, heads = model.dim, attn.num_heads
            query = F.linear(layer.attn_norm(refined), attn.in_proj_weight[:width],
                             attn.in_proj_bias[:width])
            query = query.unflatten(-1, (heads, width // heads)).transpose(1, 2)
            keys, values = memories[index]
            context = F.scaled_dot_product_attention(query, keys, values, is_causal=True)
            context = context.transpose(1, 2).flatten(-2)
            refined = refined + layer.drop(attn.out_proj(context))
            refined = refined + layer.ffn_drop(layer.ffn.fc2(F.silu(layer.ffn.fc1(layer.ffn_norm(refined)))))
        return hidden + self.loop_alpha.sigmoid() * gate * (refined - hidden)
