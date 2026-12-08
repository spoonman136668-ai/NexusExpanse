"""Block radix KV cache for immutable, causal, raw-byte model snapshots.

Only cache-owned tensor storage is charged to max_bytes. Request materialization
is a separate allocation. A prefix handle never pins or exposes shared tensors.
"""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from typing import Callable

import torch

KV = tuple[tuple[torch.Tensor, torch.Tensor], ...]
Prefill = Callable[[bytes, KV, int], tuple[torch.Tensor, KV]]


@dataclass(frozen=True)
class PrefixRef:
    _owner: object
    digest: bytes
    length: int


@dataclass(frozen=True)
class _Block:
    parent: bytes
    raw: bytes
    kv: KV
    nbytes: int


class RadixKVPrefixCache:
    """A hash-indexed fixed-edge radix tree; edges are 64 or 128 bytes.

    Namespace must identify the exact model/weights, position and attention
    configuration, dtype/device, and tenant. Use a new namespace/cache after any
    change. Full-prefix K/V must be causal and immutable across extensions.
    All tensors use (..., sequence, head_dim). One instance is thread-safe.
    """

    def __init__(self, *, namespace: str, block_size: int = 64,
                 max_bytes: int = 64 * 1024 * 1024):
        if block_size not in (64, 128) or type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("block_size must be 64/128 and max_bytes nonnegative")
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("a nonempty immutable snapshot namespace is required")
        self._namespace = namespace
        self._block_size = block_size
        self._max_bytes = max_bytes
        self._root = sha256(b"phase161/v1\0" + namespace.encode("utf-8")
                            + block_size.to_bytes(2, "big")).digest()
        self._owner = object()
        self._entries: OrderedDict[bytes, _Block] = OrderedDict()
        self._resident_bytes = 0
        self._signature = None
        self._lock = RLock()

    @property
    def block_size(self):
        return self._block_size

    @property
    def max_bytes(self):
        return self._max_bytes

    @property
    def resident_bytes(self):
        with self._lock:
            return self._resident_bytes

    @property
    def block_count(self):
        with self._lock:
            return len(self._entries)

    def _check(self, prompt: bytes, namespace: str):
        if namespace != self._namespace:
            raise ValueError("cache namespace mismatch")
        if not isinstance(prompt, bytes):
            raise TypeError("prompt must be raw bytes")

    def _edges(self, prompt):
        parent = self._root
        for start in range(0, len(prompt) - self.block_size + 1, self.block_size):
            raw = prompt[start:start + self.block_size]
            digest = sha256(parent + raw).digest()
            yield parent, digest, raw, start
            parent = digest

    def _touch(self, keys):
        # Same-access tie: ancestors newer than descendants, preserving roots
        # when possible without breaking global block LRU across requests.
        for key in reversed(keys):
            self._entries.move_to_end(key)

    def lookup(self, prompt: bytes, *, namespace: str) -> PrefixRef:
        self._check(prompt, namespace)
        with self._lock:
            keys = []
            for parent, digest, raw, _ in self._edges(prompt):
                entry = self._entries.get(digest)
                if entry is None:
                    break
                if entry.parent != parent or entry.raw != raw:
                    raise RuntimeError("digest collision or corrupt radix edge")
                keys.append(digest)
            self._touch(keys)
            return PrefixRef(self._owner, keys[-1] if keys else self._root,
                             len(keys) * self.block_size)

    @torch.no_grad()
    def materialize(self, ref: PrefixRef, *, replay_last: bool = False) -> KV:
        """Build private contiguous KV; stale handles fail, never pin storage."""
        if ref._owner is not self._owner or ref.length < 0 or ref.length % self.block_size:
            raise ValueError("invalid or foreign prefix handle")
        with self._lock:
            if ref.length == 0:
                if ref.digest != self._root:
                    raise ValueError("invalid empty handle")
                return ()
            blocks = []
            keys = []
            digest = ref.digest
            for _ in range(ref.length // self.block_size):
                entry = self._entries.get(digest)
                if entry is None:
                    raise KeyError("stale prefix handle; repeat lookup")
                blocks.append(entry.kv)
                keys.append(digest)
                digest = entry.parent
            if digest != self._root:
                raise ValueError("invalid prefix chain")
            self._touch(list(reversed(keys)))
            blocks.reverse()
            # cat allocates new storage, including for a one-block prefix.
            # Slice the last block before concatenation to replay one byte on
            # an exact hit, without caching extra next-byte logits.
            def gather(layer, side):
                parts = [block[layer][side] for block in blocks]
                if replay_last:
                    parts[-1] = parts[-1][..., :-1, :]
                return torch.cat(parts, dim=-2)
            return tuple((gather(i, 0), gather(i, 1))
                         for i in range(len(blocks[0])))

    @staticmethod
    def _validate(kv: KV, length: int):
        if not isinstance(kv, tuple) or not kv:
            raise ValueError("expected nonempty tuple of layer K/V pairs")
        signature = []
        per_byte = 0
        for pair in kv:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("expected K/V pair")
            for t in pair:
                if (not isinstance(t, torch.Tensor) or t.layout != torch.strided
                        or t.ndim < 2 or t.shape[-2] != length or t.numel() == 0
                        or t.device.type == "meta" or t.is_quantized):
                    raise ValueError("invalid KV tensor or sequence length")
                signature.append((tuple(t.shape[:-2]), t.shape[-1], t.dtype, t.device))
                per_byte += (t.numel() // length) * t.element_size()
        return tuple(signature), per_byte

    @torch.no_grad()
    def publish(self, prompt: bytes, kv: KV, *, namespace: str) -> None:
        """Admit full blocks from trusted completed causal prefill only.

        Strict global block LRU. Parents are touched after descendants, so
        normal eviction preserves ancestors. Lookup stops at any missing edge.
        An overlong prefix is admitted from its root only.
        """
        self._check(prompt, namespace)
        if not prompt:
            raise ValueError("empty prompt")
        signature, per_byte = self._validate(kv, len(prompt))
        block_bytes = per_byte * self.block_size
        with self._lock:
            if self._signature is not None and self._signature != signature:
                raise ValueError("KV layout/dtype/device changed; invalidate cache")
            if block_bytes > self.max_bytes:
                return
            self._signature = signature
            keys = []
            for parent, digest, raw, start in self._edges(prompt):
                if (len(keys) + 1) * block_bytes > self.max_bytes:
                    break
                entry = self._entries.get(digest)
                if entry is not None:
                    if entry.parent != parent or entry.raw != raw:
                        raise RuntimeError("digest collision or corrupt radix edge")
                    self._entries.move_to_end(digest)
                else:
                    while self._resident_bytes + block_bytes > self.max_bytes:
                        _, victim = self._entries.popitem(last=False)
                        self._resident_bytes -= victim.nbytes
                        del victim
                    end = start + self.block_size
                    frozen = tuple(tuple(t[..., start:end, :].detach().clone(
                        memory_format=torch.contiguous_format) for t in pair) for pair in kv)
                    actual = sum(t.untyped_storage().nbytes() for pair in frozen for t in pair)
                    if actual != block_bytes:
                        raise RuntimeError("unexpected KV storage size")
                    self._entries[digest] = _Block(parent, raw, frozen, actual)
                    self._resident_bytes += actual
                keys.append(digest)
            self._touch(keys)

    @torch.no_grad()
    def prefill(self, prompt: bytes, forward: Prefill, *, namespace: str,
                enabled: bool = True) -> tuple[torch.Tensor, KV, int]:
        """Return next-byte logits [256], private full KV, reused byte count.

        forward(suffix, private_past, absolute_start) returns [len(suffix),256]
        logits and full KV. It must not mutate weights or depend on future bytes.
        The caller must keep the model in deterministic eval mode.
        """
        self._check(prompt, namespace)
        if not prompt:
            raise ValueError("empty prompt requires model-specific BOS handling")
        reused = 0
        past = ()
        if enabled:
            with self._lock:
                ref = self.lookup(prompt, namespace=namespace)
                exact = ref.length == len(prompt)
                reused = ref.length - int(exact)
                past = self.materialize(ref, replay_last=exact)
        suffix = prompt[reused:]
        logits, full = forward(suffix, past, reused)
        if logits.shape != (len(suffix), 256):
            raise ValueError("forward must return one 256-way logit row per suffix byte")
        if enabled:
            self.publish(prompt, full, namespace=namespace)
        return logits[-1], full, reused
