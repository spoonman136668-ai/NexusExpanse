"""Standalone causal byte decoder; approximate upper-layer KV on early exit."""
import math
from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class Cache:
    k: torch.Tensor  # [layer, position, width]
    v: torch.Tensor
    length: int = 0

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.k, self.v))


class Block(nn.Module):
    def __init__(self, width, expansion):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, expansion),
                                nn.GELU(), nn.Linear(expansion, width))

    def write_kv(self, h, cache, layer):
        z = self.norm(h)
        cache.k[layer, cache.length].copy_(self.k(z.unsqueeze(0)).squeeze(0))
        cache.v[layer, cache.length].copy_(self.v(z.unsqueeze(0)).squeeze(0))
        return z

    def step(self, h, cache, layer):
        z = self.write_kv(h, cache, layer)
        end = cache.length + 1
        scores = cache.k[layer, :end] @ self.q(z.unsqueeze(0)).squeeze(0) / math.sqrt(h.numel())
        h = h + self.o((torch.softmax(scores, dim=0) @ cache.v[layer, :end]).unsqueeze(0)).squeeze(0)
        return h + self.ff(h.unsqueeze(0)).squeeze(0)


class ByteDecoder(nn.Module):
    """Single-stream reference, learned positions; no production model imports."""
    def __init__(self, width=32, expansion=128, capacity=128, depth=16):
        super().__init__()
        self.width, self.capacity = width, capacity
        self.embed = nn.Embedding(256, width)
        self.position = nn.Embedding(capacity, width)
        self.blocks = nn.ModuleList(Block(width, expansion) for _ in range(depth))
        self.final_norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, 256, bias=False)

    def new_cache(self):
        shape = (len(self.blocks), self.capacity, self.width)
        return Cache(self.embed.weight.new_zeros(shape), self.embed.weight.new_zeros(shape))

    def logits(self, h):
        return self.lm_head(self.final_norm(h).unsqueeze(0)).squeeze(0)

    @torch.no_grad()
    def step(self, byte, cache, *, enabled=False, tau=0.98, exit_layer=12):
        if self.training:
            raise RuntimeError('inference only: call eval()')
        if type(byte) is not int or not 0 <= byte <= 255:
            raise ValueError('expected a raw byte integer')
        if not 0 <= cache.length < self.capacity:
            raise ValueError('cache exhausted or invalid cursor')
        if enabled and (not 1 <= exit_layer < len(self.blocks) or not 0 <= tau <= 1):
            raise ValueError('invalid cascade configuration')
        h = self.embed.weight[byte] + self.position.weight[cache.length]
        skipped = 0
        for i, block in enumerate(self.blocks):
            h = block.step(h, cache, i)
            if enabled and i + 1 == exit_layer:
                candidate = self.logits(h)
                confidence = candidate.float().softmax(dim=-1).amax().item()
                if confidence >= tau:
                    # Each skipped layer gets its own K/V projections of the SAME
                    # bypass hidden state. No attention output or FFN is computed.
                    for j in range(i + 1, len(self.blocks)):
                        self.blocks[j].write_kv(h, cache, j)
                    skipped = len(self.blocks) - i - 1
                    cache.length += 1
                    return candidate, skipped
        cache.length += 1
        return self.logits(h), skipped

    def decode(self, data, **kwargs):
        cache = self.new_cache()
        rows, skipped = [], 0
        for byte in data:
            logits, n = self.step(byte, cache, **kwargs)
            rows.append(logits)
            skipped += n
        return torch.stack(rows), skipped, cache
