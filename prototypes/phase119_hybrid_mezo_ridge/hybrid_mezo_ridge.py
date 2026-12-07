"""Standalone alternating MeZO / FP64 ridge, with transactional anchor guard."""
import math
import torch
from torch import nn


class ByteMLP(nn.Module):
    """Causal two-byte context; no tokenizer, no KV or training-only modules."""
    def __init__(self, width=16):
        super().__init__()
        self.embedding = nn.Embedding(256, width)
        self.hidden = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(),
                                    nn.Linear(width, width), nn.Tanh())
        self.readout = nn.Linear(width, 256, bias=False)

    def features(self, x):
        if x.ndim != 2 or not x.numel() or x.dtype != torch.long or ((x < 0) | (x > 255)).any():
            raise ValueError('expected nonempty [batch,time] raw byte IDs')
        e = self.embedding(x)
        prev = torch.cat((torch.zeros_like(e[:, :1]), e[:, :-1]), dim=1)
        return self.hidden(torch.cat((prev, e), dim=-1))

    def forward(self, x):
        return self.readout(self.features(x))


def bpb(model, rows):
    # Each example is exactly two context bytes and one scored continuation.
    return nn.functional.cross_entropy(model(rows[:, :-1])[:, -1], rows[:, -1]) / math.log(2)


@torch.no_grad()
def pass_rate(model, rows):
    return (model(rows[:, :-1])[:, -1].argmax(-1) == rows[:, -1]).float().mean().item()


class Ridge:
    """Statistics for one frozen feature map; anchor logits from warm start."""
    def __init__(self, d, out=256):
        self.g = torch.zeros(d, d, dtype=torch.float64)
        self.a = torch.zeros_like(self.g)
        self.b = torch.zeros(d, out, dtype=torch.float64)
        self.c = torch.zeros_like(self.b)
        self.n = self.m = 0

    @torch.no_grad()
    def add(self, h, y, anchor=False):
        h, y = h.detach().to('cpu', torch.float64), y.detach().to('cpu', torch.float64)
        if (h.ndim != 2 or y.shape != (len(h), self.b.shape[1]) or
                h.shape[1] != len(self.g) or not len(h) or
                not torch.isfinite(h).all() or not torch.isfinite(y).all()):
            raise ValueError('invalid statistics batch')
        if anchor:
            self.a.addmm_(h.T, h); self.c.addmm_(h.T, y); self.m += len(h)
        else:
            self.g.addmm_(h.T, h); self.b.addmm_(h.T, y); self.n += len(h)

    @torch.no_grad()
    def solve(self, reg=0.01, anchor_weight=4.0):
        if not (self.n and self.m and math.isfinite(reg) and reg > 0 and
                math.isfinite(anchor_weight) and anchor_weight >= 0):
            raise ValueError('invalid ridge configuration or missing rows')
        lhs = self.g / self.n + anchor_weight * self.a / self.m
        lhs.diagonal().add_(reg)
        w = torch.linalg.solve(lhs, self.b / self.n + anchor_weight * self.c / self.m)
        if not torch.isfinite(w).all():
            raise ValueError('nonfinite ridge result')
        return w.T


@torch.no_grad()
def snapshot(params):
    return [p.detach().clone() for p in params]


@torch.no_grad()
def restore(params, saved):
    for p, v in zip(params, saved):
        p.copy_(v)


@torch.no_grad()
def mezo(params, objective, seed, eps=0.01, lr=0.03, chunk=65536):
    """Replay Gaussian noise from seed; bounded snapshots ensure exact rollback."""
    params = tuple(params)
    if (not params or len({p.untyped_storage().data_ptr() for p in params}) != len(params)
            or any(p.dtype != torch.float32 or not p.is_contiguous() or p.grad is not None for p in params)
            or not (math.isfinite(eps) and eps > 0 and math.isfinite(lr) and lr > 0 and chunk > 0)):
        raise ValueError('invalid or aliased MeZO subspace')
    saved = snapshot(params)
    def shift(scale):
        generators = {}
        for p in params:
            if p.device not in generators:
                generators[p.device] = torch.Generator(device=p.device).manual_seed(seed)
            for part in p.view(-1).split(chunk):
                z = torch.randn(part.shape, device=p.device, dtype=p.dtype, generator=generators[p.device])
                part.add_(z, alpha=scale)
    try:
        shift(eps); plus = float(objective())
        restore(params, saved); shift(-eps); minus = float(objective())
        if not (math.isfinite(plus) and math.isfinite(minus)):
            raise ValueError('nonfinite objective')
        restore(params, saved); shift(-lr * (plus - minus) / (2 * eps))
        if not all(torch.isfinite(p).all() for p in params):
            raise ValueError('nonfinite update')
    except BaseException:
        restore(params, saved)
        raise
    return plus, minus


class Hybrid:
    """Periodic alternating optimization, not exact nested bilevel differentiation."""
    @torch.no_grad()
    def __init__(self, model, anchor_fit, anchor_guard, *, k=5, cap=0.01,
                 reg=0.01, anchor_weight=4.0, eps=0.01, lr=0.03, batch=32):
        if (not isinstance(k, int) or k < 1 or not isinstance(batch, int) or batch < 1 or
                not math.isfinite(cap) or not 0 <= cap <= 0.01 or
                not math.isfinite(reg) or reg <= 0 or not math.isfinite(anchor_weight) or anchor_weight < 0):
            raise ValueError('invalid schedule or anchor guard')
        if any(p.grad is not None for p in model.parameters()):
            raise ValueError('existing gradients forbidden')
        self.model = model.eval()
        self.hidden = tuple(model.hidden.parameters())
        self.all = self.hidden + (model.readout.weight,)
        self.anchor_fit, self.anchor_guard = anchor_fit.clone(), anchor_guard.clone()
        self.anchor_logits = model(anchor_fit[:, :-1])[:, -1].detach().clone()
        self.base = float(bpb(model, anchor_guard))
        if not math.isfinite(self.base):
            raise ValueError('invalid warm-start anchor')
        self.k, self.cap, self.reg, self.anchor_weight = k, cap, reg, anchor_weight
        self.eps, self.lr, self.batch = eps, lr, batch
        self.steps = self.accepted = self.rejected = self.solves = 0
        self.donor_forward_calls = 0  # no donor API or calls exist

    @torch.no_grad()
    def ridge(self, rows):
        m = self.model
        r = Ridge(m.readout.in_features)
        for chunk in rows.split(self.batch):
            h = m.features(chunk[:, :-1])[:, -1]
            y = 8.0 * nn.functional.one_hot(chunk[:, -1], 256).float()
            r.add(h, y)
        for x, y in zip(self.anchor_fit.split(self.batch), self.anchor_logits.split(self.batch)):
            r.add(m.features(x[:, :-1])[:, -1], y, anchor=True)
        w = r.solve(self.reg, self.anchor_weight).to(m.readout.weight)
        if not torch.isfinite(w).all():
            raise ValueError('nonfinite cast')
        m.readout.weight.copy_(w)
        self.solves += 1

    @torch.no_grad()
    def step(self, rows, seed, mode='hybrid', discrete=False):
        if mode not in ('hybrid', 'mezo', 'ridge'):
            raise ValueError('unknown arm')
        if any(p.grad is not None for p in self.model.parameters()) or any(m.training for m in self.model.modules()):
            raise ValueError('requires eval mode without gradients')
        saved = snapshot(self.all)
        self.steps += 1
        try:
            if mode != 'ridge':
                def objective():
                    return -pass_rate(self.model, rows) if discrete else bpb(self.model, rows)
                mezo(self.hidden if mode == 'hybrid' else self.all, objective, seed, self.eps, self.lr)
            if mode == 'ridge' or (mode == 'hybrid' and self.steps % self.k == 0):
                self.ridge(rows)
            drift = float(bpb(self.model, self.anchor_guard)) - self.base
            ok = math.isfinite(drift) and drift <= self.cap
        except BaseException:
            restore(self.all, saved)
            raise
        if ok:
            self.accepted += 1
        else:
            restore(self.all, saved)
            self.rejected += 1
        return ok


@torch.no_grad()
def pack_int8(w):
    if w.ndim != 2 or not torch.isfinite(w).all():
        raise ValueError('expected finite matrix')
    w = w.float()
    s = w.abs().amax(1, keepdim=True) / 127
    s = torch.where(s == 0, torch.ones_like(s), s)
    return (w / s).round().clamp(-127, 127).to(torch.int8), s


@torch.no_grad()
def unpack_int8(packed):
    q, s = packed
    return q.float() * s
