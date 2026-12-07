"""Forward-only antithetic ES on selected coordinates of an existing weight.
Callbacks must be deterministic, read-only, eval-mode and return Python scalars.
Use exclusively owned, unquantized FP32/FP64 weights during adaptation.
"""
import math
import random
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Step:
    accepted: bool
    reward: float
    anchor: float
    reward_calls: int
    anchor_calls: int
    nonzero_pairs: int


class AntitheticNES:
    """No population tensors or persistent optimizer buffers; CPU seed replay.

    A transient selected-coordinate snapshot is essential for exact rollback.
    Memory is O(k + P) for k coordinates, P scalar seed/fitness records, not
    O(P*k). The selected indices are persistent metadata, not optimizer state.
    """

    def __init__(self, model, parameter, indices, anchor, *, seed=0,
                 sigma=0.25, lr=0.1, population=8, shaping="raw",
                 drift_cap=0.01):
        self.model = model
        self.weight = dict(model.named_parameters())[parameter]
        if (self.weight.dtype not in (torch.float32, torch.float64)
                or not self.weight.is_contiguous()):
            raise ValueError("contiguous FP32/FP64 weight required")
        if not isinstance(indices, torch.Tensor) or indices.dtype != torch.long:
            raise ValueError("indices must be int64 tensor")
        idx = indices.detach().flatten().to(self.weight.device).clone()
        if (not idx.numel() or idx.min().item() < 0
                or idx.max().item() >= self.weight.numel()
                or idx.unique().numel() != idx.numel()):
            raise ValueError("indices must be unique and in range")
        if (not all(math.isfinite(v) for v in (sigma, lr, drift_cap))
                or sigma <= 0 or lr <= 0 or not 0 <= drift_cap <= 0.01
                or not isinstance(population, int) or population < 1
                or shaping not in ("raw", "rank", "zscore")):
            raise ValueError("invalid NES configuration")
        self.indices, self.anchor = idx, anchor
        self.sigma, self.lr, self.population = sigma, lr, population
        self.shaping, self.drift_cap = shaping, drift_cap
        self.rng = random.Random(seed)
        self._check_model()
        with torch.no_grad():
            self.anchor_base = self._scalar(anchor())

    def _check_model(self):
        if any(m.training for m in self.model.modules()):
            raise ValueError("model must be in eval mode")
        if any(p.grad is not None for p in self.model.parameters()):
            raise ValueError("preexisting gradients are not permitted")

    @staticmethod
    def _scalar(value, reward=False):
        value = float(value)
        if not math.isfinite(value) or (reward and not 0 <= value <= 1):
            raise ValueError("nonfinite metric or reward outside [0,1]")
        return value

    def _noise(self, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(self.indices.numel(), generator=g,
                           dtype=self.weight.dtype).to(self.weight.device)

    @staticmethod
    def _shape(diffs, mode):
        # Signed absolute midranks preserve zero/ties and antithetic symmetry.
        if mode == "rank":
            mag = sorted(abs(d) for d in diffs if d != 0)
            return [math.copysign((sum(x < abs(d) for x in mag) +
                    (sum(x == abs(d) for x in mag) + 1) / 2) / len(mag), d)
                    if d else 0.0 for d in diffs]
        if mode == "zscore" and len(diffs) > 1:
            mean = sum(diffs) / len(diffs)
            sd = math.sqrt(sum((d - mean)**2 for d in diffs) / len(diffs))
            # A tied population carries no ranking information.
            return [(d - mean) / sd for d in diffs] if sd else [0.] * len(diffs)
        return list(diffs)

    @torch.no_grad()
    def step(self, reward, *, method="nes"):
        """NES, one-pair MeZO, or greedy antithetic random search control.

        Reward must be a discrete verifier pass fraction. Anchor is BPB;
        compare every proposed update to the ORIGINAL warm-start anchor.
        Any exception restores selected weights and seed stream exactly.
        """
        self._check_model()
        if method not in ("nes", "mezo", "random"):
            raise ValueError("unknown method")
        flat = self.weight.view(-1)
        base = flat.index_select(0, self.indices)
        if not torch.isfinite(base).all():
            raise ValueError("nonfinite starting weight")
        state = self.rng.getstate()
        committed = False
        def put(values):
            if not torch.isfinite(values).all():
                raise ValueError("nonfinite candidate")
            flat.index_copy_(0, self.indices, values)
        try:
            count = self.population if method == "nes" else 1
            records = []
            for _ in range(count):
                seed = self.rng.getrandbits(63)
                z = self._noise(seed)
                put(base + self.sigma * z)
                plus = self._scalar(reward(), True)
                put(base - self.sigma * z)
                minus = self._scalar(reward(), True)
                put(base)
                records.append((seed, plus, minus))
            diffs = [p - m for _, p, m in records]
            calls = 2 * count
            if method == "random":
                # Greedy search with a baseline call, no gradient estimate.
                current = self._scalar(reward(), True)
                seed, plus, minus = records[0]
                sign = (1 if plus >= minus else -1) if max(plus, minus) > current else 0
                candidate = base + sign * self.sigma * self._noise(seed)
                value = max(current, plus, minus)
                calls += 1
                put(candidate)
            else:
                coeffs = self._shape(diffs, self.shaping if method == "nes" else "raw")
                # Replay one direction at a time; candidate is transient.
                candidate = base.clone()
                for (seed, _, _), coeff in zip(records, coeffs):
                    candidate.add_(self._noise(seed), alpha=self.lr * coeff / (2 * count * self.sigma))
                put(candidate)
                value = self._scalar(reward(), True)
                calls += 1
            metric = self._scalar(self.anchor())
            self._check_model()
            committed = metric <= self.anchor_base + self.drift_cap
            return Step(committed, value, metric, calls, 1,
                        sum(d != 0 for d in diffs))
        except BaseException:
            self.rng.setstate(state)
            raise
        finally:
            if not committed:
                flat.index_copy_(0, self.indices, base)


def utf8_bytes(text):
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


@torch.no_grad()
def pack_int8(weight):
    """Reference symmetric per-row codec; not the Nexus native codec."""
    w = weight.float()
    if w.ndim != 2 or not torch.isfinite(w).all():
        raise ValueError("finite matrix required")
    scale = (w.abs().amax(1, keepdim=True) / 127).clamp_min(torch.finfo(torch.float32).tiny)
    return (w / scale).round().clamp(-127, 127).to(torch.int8), scale


@torch.no_grad()
def unpack_int8(packed):
    q, scale = packed
    return q.float() * scale
