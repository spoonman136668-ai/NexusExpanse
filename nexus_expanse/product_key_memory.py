"""Differentiable product-key lookup with sparse value reads."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def validate_pkm(num_keys, top_k, value_dim, layer_idx, depth):
    if type(num_keys) is not int or not 0 <= num_keys <= 4096:
        raise ValueError("PKM keys per side must be in 0..4096")
    if type(top_k) is not int or top_k < 1 or (num_keys and top_k > num_keys * num_keys):
        raise ValueError("PKM top-k must fit the product-key table")
    if type(value_dim) is not int or value_dim < 0:
        raise ValueError("PKM value dimension must be nonnegative (zero selects half width)")
    if type(layer_idx) is not int or not -1 <= layer_idx < depth:
        raise ValueError("PKM layer index must fit the model")


class ProductKeyMemory(nn.Module):
    def __init__(self, dim, num_keys, top_k, value_dim, seed, zero_init=False):
        super().__init__()
        if dim % 2:
            raise ValueError("PKM query width must be even")
        validate_pkm(num_keys, top_k, value_dim, 0, 1)
        self.num_keys, self.top_k, self.value_dim = num_keys, top_k, value_dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.W_q = nn.Linear(dim, dim, bias=False)
            self.query_norm = nn.LayerNorm(dim)
            self.K1 = nn.Parameter(torch.randn(num_keys, dim // 2) / math.sqrt(dim // 2))
            self.K2 = nn.Parameter(torch.randn(num_keys, dim // 2) / math.sqrt(dim // 2))
            self.V = nn.Parameter(torch.randn(num_keys * num_keys, value_dim) / math.sqrt(value_dim))
            self.W_out = nn.Linear(value_dim, dim, bias=False)
            if zero_init:
                nn.init.zeros_(self.W_out.weight)

    def lookup(self, x):
        q1, q2 = self.query_norm(self.W_q(x)).chunk(2, dim=-1)
        s1, s2 = F.linear(q1, self.K1), F.linear(q2, self.K2)
        width = min(self.top_k, self.num_keys)
        i1 = s1.argsort(dim=-1, descending=True, stable=True)[..., :width]
        i2 = s2.argsort(dim=-1, descending=True, stable=True)[..., :width]
        scores = (s1.gather(-1, i1).unsqueeze(-1) + s2.gather(-1, i2).unsqueeze(-2)).flatten(-2)
        slots = (i1.unsqueeze(-1) * self.num_keys + i2.unsqueeze(-2)).flatten(-2)
        # Lexicographic ordering makes score ties agree with flattened Cartesian lookup.
        slot_order = slots.argsort(dim=-1, stable=True)
        scores, slots = scores.gather(-1, slot_order), slots.gather(-1, slot_order)
        winners = scores.argsort(dim=-1, descending=True, stable=True)[..., :self.top_k]
        indices = slots.gather(-1, winners)
        weights = scores.gather(-1, winners).float().softmax(dim=-1)
        return indices, weights

    def forward(self, x):
        indices, weights = self.lookup(x)
        values = F.embedding(indices, self.V)
        memory = (values * weights.to(values.dtype).unsqueeze(-1)).sum(-2)
        return self.W_out(memory)


def configure_pkm(model, num_keys=0, top_k=8, value_dim=0, layer_idx=-1, zero_init=False):
    validate_pkm(num_keys, top_k, value_dim, layer_idx, len(model.layers))
    if not num_keys:
        return
    from nexus_expanse.core import NexusExpanseByteCore
    if not isinstance(model, NexusExpanseByteCore):
        raise ValueError("PKM requires the attention byte backbone")
    index = min(len(model.layers) - 1, len(model.layers) * 3 // 4) if layer_idx == -1 else layer_idx
    value_dim = value_dim or model.dim // 2
    if getattr(model, "pkm_num_keys", 0) and model.pkm_layer_idx != index:
        raise ValueError("PKM layer disagrees with the initial snapshot")
    layer = model.layers[index]
    if hasattr(layer, "pkm"):
        if (layer.pkm.num_keys, layer.pkm.top_k, layer.pkm.value_dim) != (num_keys, top_k, value_dim):
            raise ValueError("PKM configuration disagrees with the initial snapshot")
    else:
        layer.pkm = ProductKeyMemory(model.dim, num_keys, top_k, value_dim, torch.initial_seed() + 8900 + index, zero_init=zero_init)
    model.pkm_num_keys, model.pkm_top_k = num_keys, top_k
    model.pkm_value_dim, model.pkm_layer_idx = value_dim, index
