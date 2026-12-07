"""Training-only fixed-width SwiGLU recycling; no inference hooks or buffers."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


class GatedFFN(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.up = nn.Linear(width, hidden, bias=False)
        self.gate = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def activations(self, x):
        return self.up(x) * F.silu(self.gate(x))

    def forward(self, x):
        return self.down(self.activations(x))


class ByteLM(nn.Module):
    """Small causal context mixer, not the production Nexus architecture."""
    def __init__(self, width=16, hidden=24):
        super().__init__()
        self.embed = nn.Embedding(256, width)
        self.mix = nn.Linear(width, width, bias=False)
        self.ffn = GatedFFN(width, hidden)
        self.head = nn.Linear(width, 256, bias=False)

    def context(self, ids):
        x = self.embed(ids)
        # Fixed local causal shift, no persistent cache or sequence reduction.
        prev = F.pad(x[:, :-1], (0, 0, 1, 0))
        return x + self.mix(prev)

    def forward(self, ids):
        x = self.context(ids)
        return self.head(x + self.ffn(x))


@dataclass(frozen=True)
class Receipt:
    accepted: bool
    pairs: tuple
    shock: float
    reason: str


class Recycler:
    """External training state. Call observe on train data, recycle after step.

    calibration must return deterministic full-model logits on train-only data.
    No hooks, model replacement, parameter allocation, or inference changes.
    """
    def __init__(self, ffn, fraction=.05, decay=.9, dead_max=1e-4,
                 interval=12, jitter=0., seed=0):
        if not (0 <= fraction <= .5 and 0 <= decay < 1 and
                math.isfinite(dead_max) and dead_max >= 0 and interval > 0 and
                math.isfinite(jitter) and jitter >= 0):
            raise ValueError('invalid recycler configuration')
        self.ffn, self.fraction, self.decay = ffn, fraction, decay
        self.dead_max, self.interval, self.jitter = dead_max, interval, jitter
        self.ema = None
        self.rng = torch.Generator(device=ffn.up.weight.device).manual_seed(seed)

    @torch.no_grad()
    def observe(self, activations):
        if not self.fraction:
            return
        a = activations.detach().float().reshape(-1, self.ffn.up.out_features)
        v = a.abs().mean(0)
        if not torch.isfinite(v).all():
            raise ValueError('nonfinite activation statistics')
        self.ema = v.clone() if self.ema is None else self.ema.lerp_(v, 1-self.decay)

    @torch.no_grad()
    def utility(self):
        if self.ema is None:
            raise ValueError('observe training activations first')
        return self.ema * self.ffn.down.weight.float().norm(dim=0)

    @torch.no_grad()
    def recycle(self, step, optimizer, calibration, max_shock=1e-3):
        if not self.fraction or step <= 0 or step % self.interval:
            return Receipt(False, (), 0., 'disabled or not due')
        if not isinstance(optimizer, torch.optim.AdamW):
            raise TypeError('AdamW required')
        if not math.isfinite(max_shock) or max_shock < 0:
            raise ValueError('invalid shock bound')
        u = self.utility()
        if not torch.isfinite(u).all():
            raise ValueError('nonfinite utility')
        n = u.numel()
        k = min(n//2, max(1, int(n*self.fraction)))
        order = torch.argsort(u, stable=True).tolist()
        dead = [i for i in order[:k] if u[i] <= self.dead_max]
        donors = [i for i in reversed(order) if i not in dead and u[i] > self.dead_max][:len(dead)]
        pairs = tuple(zip(dead, donors))
        if not pairs:
            return Receipt(False, (), 0., 'no eligible pair')
        dead, donors = map(list, zip(*pairs))
        f = self.ffn
        params = [(f.up.weight, 0), (f.gate.weight, 0), (f.down.weight, 1)]
        owned = {id(p) for group in optimizer.param_groups for p in group['params']}
        states = []
        for p, axis in params:
            if id(p) not in owned or not p.is_floating_point():
                raise ValueError('optimizer must own floating FFN parameters')
            for name, val in optimizer.state.get(p, {}).items():
                if name in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                    if val.shape != p.shape:
                        raise ValueError('unsupported AdamW state layout')
                    states.append((val, axis))
        slots = dead + donors
        def view(p, axis):
            return p if axis == 0 else p.T
        saved = [(view(p, a), view(p, a)[slots].clone()) for p, a in params]
        saved_states = [(view(p, a), view(p, a)[dead].clone()) for p, a in states]
        rng_state = self.rng.get_state()
        ema_saved = self.ema[dead].clone()
        committed = False
        shock = float('inf')
        try:
            before = calibration().detach().clone()
            if not before.numel() or not torch.isfinite(before).all():
                raise ValueError('invalid calibration logits')
            for p, axis in params[:2]:
                v = view(p, axis)
                v[dead] = v[donors]
                if self.jitter:
                    # Opposite perturbations perpendicular to original incoming rows.
                    base = v[donors].float()
                    noise = torch.randn(base.shape, device=base.device, generator=self.rng)
                    noise -= (noise*base).sum(-1, keepdim=True)*base / base.square().sum(-1, keepdim=True).clamp_min(1e-20)
                    noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-20)
                    delta = (self.jitter * noise).to(v.dtype)
                    v[dead] += delta
                    v[donors] -= delta
            out = f.down.weight.T
            half = out[donors] * .5
            out[donors] = half
            out[dead] = half
            after = calibration().detach()
            if after.shape != before.shape or not torch.isfinite(after).all():
                return Receipt(False, pairs, shock, 'invalid post-split logits')
            shock = (after.double() - before.double()).abs().max().item()
            if shock > max_shock:
                return Receipt(False, pairs, shock, 'shock rollback')
            for v, _ in saved_states:
                v[dead] = 0
            self.ema[dead] = self.ema[donors]
            committed = True
            return Receipt(True, pairs, shock, 'accepted')
        finally:
            if not committed:
                for v, old in saved:
                    v[slots] = old
                for v, old in saved_states:
                    v[dead] = old
                self.ema[dead] = ema_saved
                self.rng.set_state(rng_state)


def pack_int8(state):
    """Prototype symmetric per-tensor codec; not the native Nexus codec."""
    packed = {}
    for name, v in state.items():
        x = v.detach().float().cpu()
        scale = x.abs().max().clamp_min(1e-12) / 127
        packed[name] = ((x/scale).round().clamp(-127,127).to(torch.int8), scale)
    return packed


def unpack_int8(packed):
    return {name: q.float()*scale for name, (q, scale) in packed.items()}
