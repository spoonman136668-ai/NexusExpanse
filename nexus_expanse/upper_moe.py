"""Capacity-preserving token-choice FFNs for packed upper boundary rows."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def validate_upper_moe(experts, top_k, aux_weight, hidden_dim, *, boundary, ffn_kind):
    if type(experts) is not int or not 0 <= experts <= 64:
        raise ValueError("upper MoE expert count must be in 0..64")
    if not experts:
        return
    if not boundary or ffn_kind != "dense":
        raise ValueError("upper MoE requires boundary compute with dense FFNs for matched matrix FLOPs")
    if type(top_k) is not int or not 1 <= top_k <= experts or hidden_dim % top_k:
        raise ValueError("upper MoE top-k must be within the expert count and divide the FFN width")
    if type(aux_weight) not in (int, float) or not math.isfinite(aux_weight) or aux_weight < 0:
        raise ValueError("upper MoE auxiliary weight must be finite and nonnegative")


class SparseUpperFFN(nn.Module):
    """Route real boundary rows independently. No routing or capacity state is cached."""

    enable_skip = False

    def __init__(self, dim, hidden_dim, experts, top_k):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.expert_hidden = hidden_dim // top_k
        self.top_k = top_k
        self.router = nn.Linear(dim, experts, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, self.expert_hidden), nn.SiLU(),
                          nn.Linear(self.expert_hidden, dim, bias=False))
            for _ in range(experts)
        )
        # The dense control adds one output bias. Keep it shared across experts.
        self.output_bias = nn.Parameter(torch.zeros(dim))

    def routing(self, rows):
        probs = self.router(rows).float().softmax(dim=-1)
        weights, selected = probs.topk(self.top_k, dim=-1)
        return probs, weights / weights.sum(dim=-1, keepdim=True), selected

    def forward(self, rows):
        probs, weights, selected = self.routing(rows)
        flat = selected.flatten()
        if not self.training and rows.shape[0] == 1:
            expert_values = torch.stack([self.experts[index](rows) for index in flat.tolist()], dim=1)
        else:
            counts = flat.bincount(minlength=len(self.experts))
            order = flat.argsort(stable=True)
            grouped = rows.index_select(0, order // self.top_k).split(counts.tolist())
            dispatched = torch.cat([expert(group) for expert, group in zip(self.experts, grouped, strict=True)
                                     if group.shape[0]])
            expert_values = torch.empty_like(dispatched).index_copy(0, order, dispatched)
            expert_values = expert_values.view(rows.shape[0], self.top_k, rows.shape[1])
        mixed = (expert_values.float() * weights.unsqueeze(-1)).sum(dim=1).to(rows.dtype)
        balance = rows.new_zeros((), dtype=torch.float32)
        if self.training:
            assignments = counts.float() / flat.numel()
            balance = len(self.experts) * (probs.mean(dim=0) * assignments).sum()
        return mixed + self.output_bias.to(rows.dtype), balance
