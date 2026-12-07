"""Training-only self-context distillation for causal 256-byte models."""
from dataclasses import dataclass
from copy import deepcopy
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Example:
    doc: bytes
    query: bytes
    target: bytes

    def __post_init__(self):
        if not all(isinstance(x, bytes) for x in (self.doc, self.query, self.target)):
            raise TypeError('expected raw bytes')
        if not self.query or not self.target:
            raise ValueError('query and target must be nonempty')
        for x in (self.doc, self.query, self.target):
            x.decode('utf-8')


def answer_logits(model, examples, opened=False):
    """Teacher forcing: predict byte j from prefix + target[:j], never byte j."""
    device = next(model.parameters()).device
    groups = {}
    for i, e in enumerate(examples):
        prefix = (e.doc if opened else b'') + e.query
        seq = prefix + e.target[:-1]
        groups.setdefault(len(seq), []).append((i, seq, len(prefix)-1, len(e.target)))
    if not groups:
        raise ValueError('empty batch')
    parts = {}
    for group in groups.values():
        x = torch.tensor([list(s) for _, s, _, _ in group], device=device)
        logits = model(x)
        if logits.shape != (*x.shape, 256):
            raise ValueError('expected [batch, length, 256] logits')
        for row, (i, _, start, length) in enumerate(group):
            parts[i] = logits[row, start:start+length]
    y = torch.tensor([b for e in examples for b in e.target], device=device)
    return torch.cat([parts[i] for i in range(len(examples))]), y


@torch.no_grad()
def open_targets(model, examples, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('invalid temperature')
    mode = model.training
    try:
        model.eval()
        logits, _ = answer_logits(model, examples, True)
        p = F.softmax(logits.float()/temperature, dim=-1)
        if not torch.isfinite(p).all():
            raise ValueError('nonfinite teacher')
        return p.detach()
    finally:
        model.train(mode)


def loss(model, examples, alpha=0.5, temperature=2., enabled=True, teacher=None):
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('invalid alpha')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('invalid temperature')
    if enabled and alpha and teacher is None:
        teacher = open_targets(model, examples, temperature)
    z, y = answer_logits(model, examples)
    ce = F.cross_entropy(z, y)
    if not enabled or alpha == 0:
        return ce
    if teacher.shape != z.shape or teacher.requires_grad or not torch.isfinite(teacher).all():
        raise ValueError('invalid detached teacher probabilities')
    if (teacher < 0).any() or not torch.allclose(teacher.sum(-1), torch.ones_like(teacher[:, 0])):
        raise ValueError('teacher is not a probability distribution')
    kl = F.kl_div(F.log_softmax(z.float()/temperature, -1), teacher, reduction='batchmean')
    return (1-alpha)*ce + alpha*temperature**2*kl


@torch.no_grad()
def bpb(model, examples):
    mode = model.training
    try:
        model.eval()
        z, y = answer_logits(model, examples)
        return F.cross_entropy(z.float(), y).item()/math.log(2)
    finally:
        model.train(mode)


class GuardedTrainer:
    """Transactional per-step guard against a fixed warm-start anchor baseline.

    Caller owns model and optimizer. No hooks, modules, cache or inference changes.
    Anchor must be held out from training; real fw128 scoring can be injected.
    """
    donor_forward_calls = 0  # no donor interface or external model exists

    def __init__(self, model, optimizer, anchor_score, max_drift=.01):
        if not 0 <= max_drift <= .01:
            raise ValueError('anchor cap must be in [0,.01]')
        self.model, self.optimizer, self.score = model, optimizer, anchor_score
        self.cap = max_drift
        self.baseline = self._score()
        if not math.isfinite(self.baseline):
            raise ValueError('invalid baseline')

    @torch.no_grad()
    def _score(self):
        mode = self.model.training
        try:
            self.model.eval()
            return float(self.score(self.model))
        finally:
            self.model.train(mode)

    def step(self, examples, **kwargs):
        m, o = self.model, self.optimizer
        weights, state = deepcopy(m.state_dict()), deepcopy(o.state_dict())
        cpu_rng = torch.get_rng_state()
        gpu_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        mode = m.training
        accepted = False
        try:
            o.zero_grad(set_to_none=True)
            value = loss(m, examples, **kwargs)
            if not torch.isfinite(value):
                return False, float('nan')
            value.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in m.parameters()):
                return False, float('nan')
            o.step()
            if any(not torch.isfinite(p).all() for p in m.parameters()):
                return False, float('nan')
            drift = self._score()-self.baseline
            accepted = math.isfinite(drift) and drift <= self.cap
            return accepted, drift
        finally:
            if not accepted:
                m.load_state_dict(weights)
                o.load_state_dict(state)
                torch.set_rng_state(cpu_rng)
                if gpu_rng is not None:
                    torch.cuda.set_rng_state_all(gpu_rng)
            o.zero_grad(set_to_none=True)
            m.train(mode)


class ByteProbe(nn.Module):
    """Small causal CPU fixture, not the Nexus architecture. No KV cache."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(512, 48), nn.Tanh(), nn.Linear(48, 256))

    def forward(self, x):
        one = F.one_hot(x, 256)
        counts = one.cumsum(1)
        features = torch.cat((counts, one), -1).float()
        # Identical kernel shapes for any prefix length, including short prefixes.
        return torch.stack([self.net(features[:, i]) for i in range(x.shape[1])], 1)


def pack_int8(state):
    """Fixture symmetric per-tensor INT8 codec; not Nexus native serialization."""
    packed = {}
    for k, w in state.items():
        scale = (w.abs().max()/127).clamp_min(torch.finfo(w.dtype).tiny)
        packed[k] = ((w/scale).round().clamp(-127,127).to(torch.int8), scale)
    return packed
