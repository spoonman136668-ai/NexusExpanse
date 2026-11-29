"""Rotary phase tables and matching full-prefix and incremental attention."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nexus_expanse.substrate import DirectMonarchLinear

MAX_ROPE_CONTEXT = 16_384
ROPE_BASE = 10_000.0
ROPE_SCALE = 1.0


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, limit, base, scale):
        super().__init__()
        if head_dim < 2 or head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        if not math.isfinite(base) or base <= 0 or not math.isfinite(scale) or scale < 1:
            raise ValueError("RoPE base must be positive and scale must be at least 1")
        try:
            effective_base = base * scale ** (head_dim / (head_dim - 2)) if head_dim > 2 else base
        except OverflowError as exc:
            raise ValueError("effective RoPE base is outside FP32") from exc
        if not 0 < effective_base <= torch.finfo(torch.float32).max:
            raise ValueError("effective RoPE base is outside FP32")
        frequencies = torch.arange(0, head_dim, 2, dtype=torch.float32).div(head_dim)
        frequencies = torch.pow(effective_base, -frequencies)
        positions = torch.arange(limit, dtype=torch.float32)
        # A two-channel head has no second frequency to stretch with the NTK base.
        if head_dim == 2:
            positions = positions / scale
        phase = positions[:, None] * frequencies
        if not torch.isfinite(phase).all():
            raise ValueError("RoPE phases are outside FP32")
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def phases(self, start, end):
        return self.cos[start:end], self.sin[start:end]


def rotate(tensor, phases):
    cosine, sine = phases
    even, odd = tensor.float().unflatten(-1, (-1, 2)).unbind(-1)
    changed = torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1)
    return changed.flatten(-2).to(dtype=tensor.dtype)


def project_qkv(attn, hidden, phases, *, exact=False):
    if exact:
        packed = token_linear(hidden, attn.in_proj_weight, attn.in_proj_bias)
    else:
        packed = F.linear(hidden, attn.in_proj_weight, attn.in_proj_bias)
    width = attn.head_dim
    q, k, v = (part.unflatten(-1, (attn.num_heads, width)).transpose(1, 2)
               for part in packed.chunk(3, dim=-1))
    return rotate(q, phases), rotate(k, phases), v


def token_linear(x, weight, bias=None):
    """Apply one fixed-geometry matrix product per token on the exact CPU path."""
    rows = x.reshape(-1, 1, x.shape[-1])
    out = torch.bmm(rows, weight.T.expand(rows.shape[0], -1, -1)).reshape(*x.shape[:-1], weight.shape[0])
    return out if bias is None else out + bias


def token_monarch(x, layer):
    # Keep each token's two block multiplications at the same reduction geometry.
    rows = x.reshape(-1, layer.n_blocks, 1, layer.b_in)
    parts = []
    # Bound scratch space when projecting all tokens of a long prefill.
    for block in rows.split(64):
        weights = layer.b1.expand(block.shape[0], -1, -1, -1).reshape(-1, layer.b_in, layer.n_blocks)
        y = torch.bmm(block.flatten(0, 1), weights).reshape(-1, layer.n_blocks, layer.n_blocks).transpose(1, 2)
        weights = layer.b2.expand(y.shape[0], -1, -1, -1).reshape(-1, layer.n_blocks, layer.b_out)
        parts.append(torch.bmm(y.reshape(-1, 1, layer.n_blocks), weights))
    out = torch.cat(parts).reshape(*x.shape[:-1], layer.out_dim)
    return out if layer.bias is None else out + layer.bias


def token_affine(x, layer, exact):
    if not exact:
        return layer(x)
    if isinstance(layer, DirectMonarchLinear):
        return token_monarch(x, layer)
    return token_linear(x, layer.weight, layer.bias)


def context(q, k, v, *, use_sdpa, causal=False, dropout=0.0):
    if use_sdpa:
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, dropout_p=dropout)
    scores = (q * q.shape[-1] ** -0.5) @ k.transpose(-1, -2)
    if causal:
        future = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(future, -torch.inf)
    probabilities = F.dropout(scores.softmax(-1), dropout, training=bool(dropout))
    return probabilities @ v


def eval_residual(layer, x, attended, *, exact):
    hidden = attended.transpose(1, 2).flatten(-2)
    residual = x + token_affine(hidden, layer.attn.out_proj, exact)
    pre_ffn = layer.ffn_norm(residual)
    scores = token_affine(pre_ffn.detach(), layer.ffn.gate_proj, exact).squeeze(-1)
    deep = scores >= layer.ffn.tau_eval if layer.ffn.enable_skip else torch.ones_like(scores, dtype=torch.bool)
    inner = F.silu(token_affine(pre_ffn, layer.ffn.fc1, exact))
    delta = token_affine(inner, layer.ffn.fc2, exact)
    return residual, residual + torch.where(deep.unsqueeze(-1), delta, 0.0), scores, deep
