"""Phase 144: standalone, causal byte stem reference (PyTorch only).

No donor, tokenizer, repository runtime imports or fused kernel. Recurrent state
is [B,H,R,R]; the scalar position counter is not a KV tensor. The training
path scans each layer in bounded chunks, preserving autograd across chunks.
"""
from __future__ import annotations

import io
import math
import struct
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class Cache:
    position: int = 0
    kv: tuple[Tensor, Tensor] | None = None
    state: Tensor | None = None

    def nbytes(self) -> int:
        tensors = self.kv if self.kv is not None else (() if self.state is None else (self.state,))
        return sum(t.numel() * t.element_size() for t in tensors)


class CausalBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads or (width // heads) % 2:
            raise ValueError('head width must be positive and even')
        self.heads, self.rank = heads, width // heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))
        self.register_buffer('freq', 10000.0 ** (-torch.arange(0, self.rank, 2).float() / self.rank), persistent=False)

    def _rope(self, x: Tensor, pos: int) -> Tensor:
        theta = self.freq * pos
        c, s = theta.cos().to(x.dtype), theta.sin().to(x.dtype)
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a*c-b*s, a*s+b*c), -1).flatten(-2)

    def step(self, x: Tensor, cache: Cache, recurrent: bool) -> tuple[Tensor, Cache]:
        if recurrent and cache.kv is not None or not recurrent and cache.state is not None:
            raise ValueError('cache mode mismatch; reset before switching modes')
        b = x.shape[0]
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, self.rank).unbind(1)
        q, k = self._rope(q, cache.position), self._rope(k, cache.position)
        if recurrent:
            # Parameter-neutral gates derived from current byte features. Bounded
            # decay and normalized features make the additive update stable.
            decay = (0.80 + 0.19 * torch.sigmoid(k.mean(-1)))[..., None, None]
            write = torch.sigmoid(v.mean(-1))[..., None, None]
            k, q = k.tanh() / math.sqrt(self.rank), q.tanh() / math.sqrt(self.rank)
            old = cache.state
            if old is None:
                old = x.new_zeros(b, self.heads, self.rank, self.rank)
            state = decay * old + write * (k.unsqueeze(-1) * v.unsqueeze(-2))
            y = (q.unsqueeze(-1) * state).sum(-2)
            next_cache = Cache(cache.position + 1, state=state)
        else:
            k, v = k.unsqueeze(2), v.unsqueeze(2)
            if cache.kv is not None:
                k = torch.cat((cache.kv[0], k), dim=2)
                v = torch.cat((cache.kv[1], v), dim=2)
            scores = (q.unsqueeze(2) * k).sum(-1) / math.sqrt(self.rank)
            y = (scores.softmax(-1).unsqueeze(-1) * v).sum(2)
            next_cache = Cache(cache.position + 1, kv=(k, v))
        x = x + self.out(y.reshape(b, -1))
        return x + self.ff(x), next_cache

    def scan(self, x: Tensor, cache: Cache, recurrent: bool, chunk_size: int) -> tuple[Tensor, Cache]:
        # Per-position projection shapes are invariant to prefix length. This
        # deliberately trades throughput for exact prefix causality on CPU.
        parts = []
        for start in range(0, x.shape[1], chunk_size):
            chunk = []
            for pos in range(start, min(start + chunk_size, x.shape[1])):
                y, cache = self.step(x[:, pos], cache, recurrent)
                chunk.append(y)
            parts.append(torch.stack(chunk, dim=1))
        return torch.cat(parts, dim=1), cache


class AllAttentionStem(nn.Module):
    """Control: four attention layers; identical weights/shapes to hybrid."""
    def __init__(self, width: int = 32, heads: int = 4):
        super().__init__()
        self.layers = nn.ModuleList(CausalBlock(width, heads) for _ in range(4))

    def recurrent(self, index: int) -> bool:
        return False

    def empty_cache(self) -> tuple[Cache, ...]:
        return tuple(Cache() for _ in self.layers)

    def step(self, x: Tensor, caches: tuple[Cache, ...]) -> tuple[Tensor, tuple[Cache, ...]]:
        if len(caches) != 4:
            raise ValueError('expected four stem caches')
        out = []
        for i, layer in enumerate(self.layers):
            x, c = layer.step(x, caches[i], self.recurrent(i))
            out.append(c)
        return x, tuple(out)

    def forward(self, x: Tensor, caches: tuple[Cache, ...] | None = None,
                chunk_size: int = 32) -> tuple[Tensor, tuple[Cache, ...]]:
        if x.ndim != 3 or x.shape[1] == 0 or chunk_size < 1:
            raise ValueError('expected nonempty [B,T,D] and positive chunk size')
        caches = self.empty_cache() if caches is None else caches
        if len(caches) != 4:
            raise ValueError('expected four stem caches')
        out = []
        for i, layer in enumerate(self.layers):
            x, c = layer.scan(x, caches[i], self.recurrent(i), chunk_size)
            out.append(c)
        return x, tuple(out)


class HybridSSMByteStem(AllAttentionStem):
    def __init__(self, width: int = 32, heads: int = 4, enabled: bool = True):
        super().__init__(width, heads)
        self.enabled = enabled

    def recurrent(self, index: int) -> bool:
        return self.enabled and index < 3


@dataclass(frozen=True)
class ModelCache:
    stem: tuple[Cache, ...]
    upper: tuple[Cache, ...]
    last_upper: Tensor | None = None
    position: int = 0


class ByteModel(nn.Module):
    """Raw bytes; every fourth byte enters exact causal upper attention.

    The latest completed boundary output is added to the current stem state;
    no future boundary is used. This is a reference routing convention, not a
    claim of parity with Nexus's production routing.
    """
    donor_forward_calls = 0

    def __init__(self, width: int = 32, heads: int = 4, upper_layers: int = 12,
                 hybrid: bool = True):
        super().__init__()
        self.embed = nn.Embedding(256, width)
        self.stem = HybridSSMByteStem(width, heads, enabled=hybrid)
        self.upper = nn.ModuleList(CausalBlock(width, heads) for _ in range(upper_layers))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256))

    def empty_cache(self) -> ModelCache:
        return ModelCache(self.stem.empty_cache(), tuple(Cache() for _ in self.upper))

    @staticmethod
    def _validate(ids: Tensor, ndim: int) -> None:
        if ids.ndim != ndim or ids.dtype != torch.long or ids.numel() == 0:
            raise ValueError('nonempty torch.long raw byte IDs required')
        if bool(((ids < 0) | (ids > 255)).any()):
            raise ValueError('raw byte IDs outside 0..255')

    def _boundary(self, x: Tensor, upper: tuple[Cache, ...]) -> tuple[Tensor, tuple[Cache, ...]]:
        out = []
        for layer, c in zip(self.upper, upper):
            x, c = layer.step(x, c, False)
            out.append(c)
        return x, tuple(out)

    def step(self, ids: Tensor, cache: ModelCache | None = None) -> tuple[Tensor, ModelCache]:
        self._validate(ids, 1)
        cache = self.empty_cache() if cache is None else cache
        x, stem = self.stem.step(self.embed(ids), cache.stem)
        last, upper = cache.last_upper, cache.upper
        if self.upper and (cache.position + 1) % 4 == 0:
            last, upper = self._boundary(x, upper)
        logits = self.head(x if last is None else x + last)
        return logits, ModelCache(stem, upper, last, cache.position + 1)

    def forward(self, ids: Tensor, cache: ModelCache | None = None,
                chunk_size: int = 32) -> tuple[Tensor, ModelCache]:
        self._validate(ids, 2)
        cache = self.empty_cache() if cache is None else cache
        x, stem = self.stem(self.embed(ids), cache.stem, chunk_size)
        last, upper = cache.last_upper, cache.upper
        logits = []
        for i in range(ids.shape[1]):
            z = x[:, i]
            if self.upper and (cache.position + i + 1) % 4 == 0:
                last, upper = self._boundary(z, upper)
            logits.append(self.head(z if last is None else z + last))
        return torch.stack(logits, 1), ModelCache(stem, upper, last, cache.position + ids.shape[1])


def stem_cache_bytes(caches: tuple[Cache, ...]) -> int:
    """Count persistent logical tensor bytes, not allocator or workspace."""
    return sum(c.nbytes() for c in caches)


def expected_stem_bytes(length: int, width: int, heads: int, hybrid: bool,
                        element_size: int = 4, batch: int = 1) -> int:
    if length < 1 or heads < 1 or width % heads:
        raise ValueError('invalid dimensions')
    kv = 2 * length * width
    state = heads * (width // heads) ** 2
    return batch * element_size * (kv + 3 * state if hybrid else 4 * kv)


def pack_int8(model: nn.Module) -> bytes:
    """Canonical symmetric per-tensor INT8 weight snapshot (not lossless FP32)."""
    buf = io.BytesIO()
    buf.write(b'P144I8\x01')
    state = model.state_dict()
    buf.write(struct.pack('<I', len(state)))
    for name, value in sorted(state.items()):
        x = value.detach().cpu().float().contiguous()
        if not torch.isfinite(x).all():
            raise ValueError('nonfinite weight')
        scale = max(float(x.abs().max()) / 127, 1e-12)
        # Canonical float32 scale, used for both quantization and reconstruction.
        scale = struct.unpack('<f', struct.pack('<f', scale))[0]
        q = (x / scale).round().clamp(-127, 127).to(torch.int8)
        key = name.encode('utf8')
        buf.write(struct.pack('<H', len(key)) + key + struct.pack('<B', x.ndim))
        buf.write(struct.pack('<' + 'I'*x.ndim, *x.shape))
        buf.write(struct.pack('<f', scale))
        buf.write(bytes(q.flatten().view(torch.uint8).tolist()))
    return buf.getvalue()


def load_int8(model: nn.Module, payload: bytes) -> None:
    """Decode own trusted format; strict shape/key and trailing-byte checks."""
    buf = io.BytesIO(payload)
    def read(n: int) -> bytes:
        b = buf.read(n)
        if len(b) != n:
            raise ValueError('truncated snapshot')
        return b
    if read(7) != b'P144I8\x01':
        raise ValueError('invalid snapshot magic')
    expected = model.state_dict()
    count, = struct.unpack('<I', read(4))
    if count != len(expected):
        raise ValueError('wrong tensor count')
    state = {}
    for _ in range(count):
        n, = struct.unpack('<H', read(2))
        name = read(n).decode('utf8')
        ndim, = struct.unpack('<B', read(1))
        shape = struct.unpack('<'+'I'*ndim, read(4*ndim))
        scale, = struct.unpack('<f', read(4))
        if name not in expected or name in state or tuple(expected[name].shape) != shape or not math.isfinite(scale) or scale <= 0:
            raise ValueError('invalid tensor metadata')
        q = torch.frombuffer(bytearray(read(math.prod(shape))), dtype=torch.int8).clone().reshape(shape)
        if bool((q == -128).any()):
            raise ValueError('noncanonical INT8 value')
        state[name] = q.float() * scale
    if buf.read(1):
        raise ValueError('trailing snapshot bytes')
    model.load_state_dict(state, strict=True)
