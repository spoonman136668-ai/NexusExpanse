"""Standalone raw-byte transformer morphs; no Nexus runtime dependency."""
import copy
import math
from dataclasses import dataclass, replace
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    width: int = 8
    heads: int = 1
    ffn: int = 16
    depth: int = 1
    context: int = 32

    def __post_init__(self):
        if min(self.width, self.heads, self.ffn, self.depth, self.context) < 1 or self.width % self.heads:
            raise ValueError("invalid transformer dimensions")


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.n1, self.n2 = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.q, self.k, self.v, self.o = [nn.Linear(c.width, c.width) for _ in range(4)]
        self.up, self.down = nn.Linear(c.width, c.ffn), nn.Linear(c.ffn, c.width)

    def forward(self, x, mask):
        b, t, d = x.shape
        h = self.heads
        z = self.n1(x)
        q, k, v = [p(z).reshape(b, t, h, d // h).transpose(1, 2) for p in (self.q, self.k, self.v)]
        a = ((q @ k.transpose(-2, -1)) / math.sqrt(d // h)).masked_fill(mask, -torch.inf).softmax(-1)
        x = x + self.o((a @ v).transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class Brain(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.config = c
        self.embed, self.pos = nn.Embedding(256, c.width), nn.Embedding(c.context, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.depth))
        self.norm, self.head = nn.LayerNorm(c.width), nn.Linear(c.width, 256)
        self.donor_forward_calls = 0

    def forward(self, ids):
        if ids.ndim != 2 or not 0 < ids.shape[1] <= self.config.context or ids.dtype != torch.long:
            raise ValueError("expected [batch, time] long byte IDs within context")
        if (ids < 0).any() or (ids > 255).any():
            raise ValueError("raw bytes only")
        t = ids.shape[1]
        # Fixed kernel shapes eliminate length-dependent rounding in prefix probes.
        ids = F.pad(ids, (0, self.config.context - t))
        p = torch.arange(self.config.context, device=ids.device)
        x = self.embed(ids) + self.pos(p)
        mask = p[None, :] > p[:, None]
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.norm(x))[:, :t]


@torch.no_grad()
def grow_depth(model, new_depth):
    c = model.config
    if new_depth < c.depth:
        raise ValueError("cannot shrink depth")
    out = copy.deepcopy(model)
    out.config = replace(c, depth=new_depth)
    blocks = []
    for i, old in enumerate(out.blocks):
        blocks.append(old)
        for _ in range((i + 1) * new_depth // c.depth - i * new_depth // c.depth - 1):
            b = Block(c).to(old.o.weight)
            for p in (b.o, b.down):
                p.weight.zero_(); p.bias.zero_()
            blocks.append(b)
    out.blocks = nn.ModuleList(blocks)
    return out.train(model.training)


@torch.no_grad()
def grow_width(model, new_ffn, new_width=None, noise=0.0, seed=0):
    c = model.config
    d = c.width if new_width is None else new_width
    if d < c.width or d % c.width or new_ffn < c.ffn or not math.isfinite(noise) or noise < 0:
        raise ValueError("require integer residual multiplier and nonshrinking FFN")
    r = d // c.width
    out = Brain(replace(c, width=d, heads=c.heads * r, ffn=new_ffn)).to(model.embed.weight)
    dev = model.embed.weight.device
    hi = torch.arange(c.width, device=dev).repeat(r)
    fi = torch.arange(new_ffn, device=dev) % c.ffn
    counts = torch.bincount(fi, minlength=c.ffn)[fi]
    ones = torch.ones(d, device=dev)
    def linear(dst, src, rows, cols, div):
        dst.weight.copy_(src.weight[rows][:, cols] / div)
        dst.bias.copy_(src.bias[rows])
    def norm(dst, src):
        dst.weight.copy_(src.weight[hi]); dst.bias.copy_(src.bias[hi])
    out.embed.weight.copy_(model.embed.weight[:, hi]); out.pos.weight.copy_(model.pos.weight[:, hi])
    norm(out.norm, model.norm)
    linear(out.head, model.head, torch.arange(256, device=dev), hi, ones * r)
    g = torch.Generator(device=dev).manual_seed(seed)
    for dst, src in zip(out.blocks, model.blocks):
        norm(dst.n1, src.n1); norm(dst.n2, src.n2)
        for name in ('q', 'k', 'v', 'o'):
            linear(getattr(dst, name), getattr(src, name), hi, hi, ones * r)
        linear(dst.up, src.up, fi, hi, ones * r)
        linear(dst.down, src.down, hi, fi, counts)
        if noise:
            dst.up.weight.add_(torch.randn(dst.up.weight.shape, generator=g, device=dev, dtype=dst.up.weight.dtype) * noise)
    return out.train(model.training)


@torch.no_grad()
def pack_int8(model):
    packed = {}
    for k, v in model.state_dict().items():
        f = v.detach().cpu().float()
        if not torch.isfinite(f).all():
            raise ValueError("nonfinite weight")
        scale = f.abs().max() / 127
        if scale == 0:
            scale = torch.ones_like(scale)
        packed[k] = ((f / scale).round().clamp(-127, 127).to(torch.int8), scale)
    return packed


@torch.no_grad()
def unpack_int8(model, packed):
    model.load_state_dict({k: q.float() * s for k, (q, s) in packed.items()}, strict=True)
    return model
