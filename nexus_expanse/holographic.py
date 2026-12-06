"""Orthogonal input and output transforms around one native shared FFN."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import math

import torch
from torch import nn

from nexus_expanse.substrate import CausalGatedMonarchFFN


DEFAULT_BIAS_GAMMA = 0.1
ROUTER_LOGIT_CAP = 0.5


_record_load = ContextVar("holographic_record_load", default=True)


@contextmanager
def _without_load_recording():
    token = _record_load.set(False)
    try:
        yield
    finally:
        _record_load.reset(token)


def checkpoint_contexts():
    return nullcontext(), _without_load_recording()


def validate_holographic(modes, top_k, gamma):
    if type(modes) is not int or not 0 <= modes <= 64:
        raise ValueError("holographic modes must be in 0..64")
    if type(top_k) is not int or top_k < 1 or top_k > max(1, modes):
        raise ValueError("holographic top-k must be positive and at most the mode count")
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("holographic bias gamma must be finite and nonnegative")


def block_fwht(x):
    """Apply the normalized Sylvester transform independently to each block."""
    width = x.shape[-1]
    if width == 0:
        raise ValueError("FWHT needs a nonempty feature axis")
    block = width & -width
    if block == 1:
        return x
    work = x.float() if x.dtype in (torch.bfloat16, torch.float16) else x
    span = 1
    while span < block:
        grouped = work.reshape(*x.shape[:-1], -1, 2, span)
        left, right = grouped.unbind(-2)
        work = torch.stack((left + right, left - right), dim=-2).reshape(x.shape)
        span *= 2
    return (work * (1 / math.sqrt(block))).to(x.dtype)


def _keys(modes, dim, rng):
    if (2 * modes - 1).bit_length() > dim:
        raise ValueError("feature width is too small for distinct holographic keys")
    rows = []
    seen = set()
    while len(rows) < 2 * modes:
        bits = torch.randint(0, 2, (dim,), generator=rng, dtype=torch.uint8)
        signature = bytes(bits.tolist())
        if signature not in seen:
            seen.add(signature)
            rows.append(bits.float().mul_(2).sub_(1))
    return torch.stack(rows).chunk(2)


class HolographicFFN(CausalGatedMonarchFFN):
    def __init__(self, shared, modes, top_k, gamma, rng):
        # Keep the original projections under their native state-dict names.
        nn.Module.__init__(self)
        self.dim, self.enable_skip = shared.dim, shared.enable_skip
        self.target_skip_rate = shared.target_skip_rate
        self.fc1, self.fc2, self.gate_proj = shared.fc1, shared.fc2, shared.gate_proj
        self.register_buffer("tau_eval", shared.tau_eval)
        self.modes, self.top_k, self.gamma = modes, top_k, gamma
        in_key, out_key = _keys(modes, self.dim, rng)
        self.in_key, self.out_key = nn.Parameter(in_key), nn.Parameter(out_key)
        with torch.random.fork_rng(devices=[]):
            self.router = nn.Linear(self.dim, modes, bias=False)
        bound = 1 / math.sqrt(self.dim)
        with torch.no_grad():
            self.router.weight.uniform_(-bound, bound, generator=rng)
        self.register_buffer("router_bias", torch.zeros(modes))
        self.register_buffer("_load", torch.zeros(modes, dtype=torch.long), persistent=False)

    def select_modes(self, raw_logits):
        logits = ROUTER_LOGIT_CAP * (raw_logits.float() / ROUTER_LOGIT_CAP).tanh()
        scores = logits.detach() + self.router_bias
        if self.top_k == 1:
            return logits, scores.argmax(dim=-1, keepdim=True)
        return logits, scores.argsort(descending=True, stable=True)[..., :self.top_k]

    def route(self, x):
        return self.select_modes(self.router(x))

    def project(self, x):
        logits, chosen = self.route(x)
        if self.training and _record_load.get():
            with torch.no_grad():
                self._load.add_(chosen.flatten().bincount(minlength=self.modes))
        rotated = block_fwht(x.unsqueeze(-2) * self.in_key[chosen])
        result = block_fwht(super().project(rotated)) * self.out_key[chosen]
        if self.top_k == 1:
            result = result.squeeze(-2)
            if self.training:
                # Exact unit forward weight with a cross-entropy gradient for the
                # router. No unselected mode runs its physical FFN projections.
                probs = logits.softmax(dim=-1)
                selected = probs.gather(-1, chosen)
                result = result * (1.0 + (selected - selected.detach())).to(result.dtype)
            return result
        unbiased = logits.gather(-1, chosen)
        return (result * unbiased.softmax(-1).unsqueeze(-1).to(result.dtype)).sum(-2)

    @torch.no_grad()
    def finish_step(self):
        total = self._load.sum()
        # Use the same fractions regardless of batch size or gradient accumulation.
        # An empty step has zero error and must leave the persisted bias alone.
        correction = (total - self.modes * self._load).float() / (self.modes * total.clamp_min(1))
        self.router_bias.add_(correction, alpha=self.gamma)
        self._load.zero_()


def finish_holographic_step(model):
    if getattr(model, "holographic_modes", 0):
        for layer in model.layers[model.holographic_start:]:
            layer.ffn.finish_step()
