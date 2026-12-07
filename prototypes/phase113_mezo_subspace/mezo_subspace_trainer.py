"""Seed-replayed, forward-only MeZO; no model wrappers or optimizer tensors."""
import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import nn


@dataclass(frozen=True)
class Block:
    name: str
    start: int = 0
    stop: Optional[int] = None  # contiguous flattened interval


@dataclass(frozen=True)
class Step:
    seed: int
    plus: float
    minus: float
    projected: float
    applied: float
    forward_evaluations: int = 2


def utf8(text: str) -> torch.Tensor:
    return torch.tensor(list(text.encode('utf-8')), dtype=torch.long)


@torch.no_grad()
def byte_bpb(model: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    if tokens.dtype != torch.long or tokens.ndim != 2 or tokens.shape[1] < 2:
        raise ValueError('expected [batch, time>=2] long byte IDs')
    if bool(((tokens < 0) | (tokens > 255)).any()):
        raise ValueError('invalid byte IDs')
    logits = model(tokens[:, :-1])
    if logits.shape != (*tokens[:, :-1].shape, 256):
        raise ValueError('expected exactly 256 output logits per byte')
    return nn.functional.cross_entropy(logits.float().reshape(-1, 256),
                                       tokens[:, 1:].reshape(-1)) / math.log(2)


@torch.no_grad()
def exact_match_loss(model: nn.Module, prompt: torch.Tensor,
                     expected: torch.Tensor) -> torch.Tensor:
    """Minimize negative greedy exact-byte match rate; no teacher forcing."""
    if (prompt.ndim != 2 or expected.ndim != 2 or prompt.shape[0] != expected.shape[0]
            or prompt.shape[1] == 0 or expected.shape[1] == 0):
        raise ValueError('nonempty batch-aligned prompt and continuation required')
    for ids in (prompt, expected):
        if ids.dtype != torch.long or bool(((ids < 0) | (ids > 255)).any()):
            raise ValueError('invalid byte IDs')
    seq = prompt
    for _ in range(expected.shape[1]):
        logits = model(seq)
        if logits.shape != (*seq.shape, 256):
            raise ValueError('expected 256 byte logits')
        seq = torch.cat((seq, logits[:, -1].argmax(-1, keepdim=True)), dim=1)
    return -(seq[:, -expected.shape[1]:] == expected).all(-1).float().mean()


class MeZO:
    """FP32 selected storage only. Other parameters can stay BF16/INT8.

    The objective must be deterministic, finite and read-only, with cache off.
    Exclusive model ownership is required during step. No checkpoint rollback
    is implied by floating-point seed replay. Chunk size and block order are
    part of the seed contract; replay is within the same device/build.
    """
    def __init__(self, model: nn.Module, blocks: tuple[Block, ...], *,
                 eps: float = 0.01, lr: float = 0.01, chunk: int = 65536):
        if not (math.isfinite(eps) and eps > 0 and math.isfinite(lr) and lr > 0
                and isinstance(chunk, int) and chunk > 0 and blocks):
            raise ValueError('invalid MeZO configuration')
        self.model, self.blocks = model, tuple(blocks)
        self.eps, self.lr, self.chunk = eps, lr, chunk
        self._views()  # validate without storing tensor views

    def _views(self):
        params = dict(self.model.named_parameters())
        if any(p.grad is not None for p in params.values()):
            raise ValueError('existing gradient buffers are forbidden')
        result, intervals, storage = [], {}, {}
        for b in self.blocks:
            p = params[b.name]
            if p.dtype != torch.float32 or not p.is_contiguous():
                raise ValueError('selected storage must be contiguous FP32')
            key = (p.device, p.untyped_storage().data_ptr())
            if key in storage and storage[key] != b.name:
                raise ValueError('aliased selected storage')
            storage[key] = b.name
            stop = p.numel() if b.stop is None else b.stop
            if not 0 <= b.start < stop <= p.numel():
                raise ValueError('invalid block bounds')
            for a, z in intervals.setdefault(b.name, []):
                if b.start < z and a < stop:
                    raise ValueError('overlapping blocks')
            intervals[b.name].append((b.start, stop))
            result.append(p.view(-1)[b.start:stop])
        # Reject storage aliases with unselected parameters too.
        for name, p in self.model.named_parameters(remove_duplicate=False):
            key = (p.device, p.untyped_storage().data_ptr())
            if key in storage and storage[key] != name:
                raise ValueError('tied or aliased selected parameter')
        return result

    @torch.no_grad()
    def perturb(self, seed: int, scale: float):
        if not isinstance(seed, int) or not 0 <= seed < 2**63 or not math.isfinite(scale):
            raise ValueError('invalid perturbation')
        if scale == 0:
            return
        views = self._views()
        generators = {}
        for view in views:
            device = view.device
            if device not in generators:
                generators[device] = torch.Generator(device=device).manual_seed(seed)
            for start in range(0, view.numel(), self.chunk):
                part = view[start:start+self.chunk]
                z = torch.randn(part.shape, dtype=part.dtype, device=device,
                                generator=generators[device])
                part.add_(z, alpha=scale)
                del z

    @torch.no_grad()
    def step(self, objective: Callable[[nn.Module], object], seed: int, *,
             random_control: bool = False) -> Step:
        """Two evaluations; control uses same magnitude, randomized sign."""
        if any(m.training for m in self.model.modules()):
            raise ValueError('call model.eval() before adaptation')
        def evaluate():
            value = objective(self.model)
            if isinstance(value, torch.Tensor) and value.numel() != 1:
                raise ValueError('objective must be scalar')
            value = float(value)
            if not math.isfinite(value):
                raise ValueError('nonfinite objective')
            return value

        self.perturb(seed, self.eps)
        try:
            plus = evaluate()
        except BaseException:
            self.perturb(seed, -self.eps)
            raise
        self.perturb(seed, -2 * self.eps)
        try:
            minus = evaluate()
        finally:
            self.perturb(seed, self.eps)
        g = (plus - minus) / (2 * self.eps)
        applied = g
        if random_control:
            rng = torch.Generator(device='cpu').manual_seed(seed ^ 0x5A17)
            applied = abs(g) * (1 if int(torch.randint(0, 2, (), generator=rng)) else -1)
        self.perturb(seed, -self.lr * applied)
        return Step(seed, plus, minus, g, applied)
