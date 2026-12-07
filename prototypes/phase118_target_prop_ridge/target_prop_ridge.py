"""Phase 118 standalone: local difference targets + damped affine ridge.
Training uses preactivation states; tanh is applied before subsequent affine maps.
No inverse maps are registered on the inference network. CPU/FP32 reference.
"""
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (11, 22, 33, 44, 55)
EPOCHS = 16
PHASE115_SOURCE = '075ca92db12d53ca6178a8f425ffe0d60d9aad53'


class ByteNetwork(nn.Module):
    def __init__(self, width=48, depth=3, context=4):
        super().__init__()
        if min(width, depth, context) < 1:
            raise ValueError('positive dimensions required')
        self.context = context
        dims = [context * 256] + [width] * (depth - 1) + [256]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))

    def features(self, x):
        if x.ndim != 2 or x.dtype != torch.long or not x.numel():
            raise ValueError('expected nonempty [batch,time] int64 bytes')
        if bool(((x < 0) | (x > 255)).any()):
            raise ValueError('byte outside 0..255')
        w = F.pad(x, (self.context-1, 0), value=256).unfold(1, self.context, 1)
        return F.one_hot(w, 257)[..., :256].flatten(-2).to(self.layers[0].weight.dtype)

    def predict(self, i, h):
        return self.layers[i](h if i == 0 else h.tanh())

    def states(self, x):
        h = [self.features(x).flatten(0, 1)]
        for i in range(len(self.layers)):
            h.append(self.predict(i, h[-1]))
        return h

    def forward(self, x):
        # Fixed per-position GEMM shape prevents length-dependent FP rounding.
        # No claim of optimized decode performance or native Nexus parity.
        features = self.features(x)
        out = []
        for a in features.unbind(1):
            for i in range(len(self.layers)):
                a = self.predict(i, a)
            out.append(a)
        return torch.stack(out, dim=1)

    def training_logits(self, x):
        return self.states(x)[-1]


def check_targets(x, y):
    if y.shape != x.shape or y.dtype != torch.long or bool(((y < 0) | (y > 255)).any()):
        raise ValueError('invalid byte targets')


def storage_bytes(tensors):
    sizes = {}
    for t in tensors:
        s = t.untyped_storage()
        sizes[(t.device, s.data_ptr())] = s.nbytes()
    return sum(sizes.values())


@torch.no_grad()
def ridge(a, b, damping):
    """Solve min ||[a,1] X - b||^2 + damping ||X||^2 (bias included).
    Smaller primal/dual SPD system; FP64 solve then cast to input dtype.
    """
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0] or not a.shape[0]:
        raise ValueError('incompatible ridge matrices')
    if not math.isfinite(damping) or damping <= 0:
        raise ValueError('positive finite damping required')
    d = torch.cat((a.double(), torch.ones_like(a[:, :1], dtype=torch.float64)), 1)
    v = b.double()
    n, p = d.shape
    if n < p:
        gram = d @ d.T
        gram.diagonal().add_(damping)
        result = d.T @ torch.linalg.solve(gram, v)
    else:
        gram = d.T @ d
        gram.diagonal().add_(damping)
        result = torch.linalg.solve(gram, d.T @ v)
    if not bool(result.isfinite().all()):
        raise FloatingPointError('nonfinite ridge solve')
    return result.to(a.dtype)


@torch.no_grad()
def affine(a, coeff):
    return a @ coeff[:-1] + coeff[-1]


class TargetPropRidge:
    """Training-only inverses for learned hidden states, not the fixed byte input.
    Inverses refit against current forward weights on each minibatch. Targets
    are frozen before any weight mutation. Ridge solves a residual correction
    rather than replacing existing weights, with damping and interpolation.
    """
    def __init__(self, model, inverse_ridge=0.1, forward_ridge=1.0,
                 noise=0.05, target_rate=0.5, update_rate=0.5, seed=0):
        args = (inverse_ridge, forward_ridge, noise, target_rate, update_rate)
        if not all(math.isfinite(x) and x > 0 for x in args) or update_rate > 1:
            raise ValueError('invalid trainer configuration')
        self.model = model
        self.inverse_ridge, self.forward_ridge = inverse_ridge, forward_ridge
        self.noise, self.target_rate, self.update_rate = noise, target_rate, update_rate
        self.generator = torch.Generator(device=model.layers[0].weight.device).manual_seed(seed)
        self.inverses = {}

    @torch.no_grad()
    def fit_inverse(self, i, h):
        if not 1 <= i < len(self.model.layers):
            raise ValueError('only hidden-state inverses are needed')
        noisy = h + self.noise * torch.randn(h.shape, generator=self.generator,
                                            dtype=h.dtype, device=h.device)
        encoded = torch.cat((self.model.predict(i, h), self.model.predict(i, noisy)), 0)
        self.inverses[i] = ridge(encoded, torch.cat((h, h), 0), self.inverse_ridge)

    @torch.no_grad()
    def targets(self, h, y):
        t = [None] * len(h)
        # Local output error only; no transport of downstream derivatives.
        t[-1] = h[-1] + self.target_rate * (F.one_hot(y, 256).to(h[-1]) - h[-1].softmax(-1))
        for i in range(len(self.model.layers)-1, 0, -1):
            g = self.inverses[i]
            t[i] = h[i] + affine(t[i+1], g) - affine(h[i+1], g)
        return t

    @torch.no_grad()
    def step(self, x, y):
        check_targets(x, y)
        if any(p.grad is not None for p in self.model.parameters()):
            raise ValueError('existing gradient buffer')
        h = self.model.states(x)
        for i in range(1, len(self.model.layers)):
            self.fit_inverse(i, h[i])
        t = self.targets(h, y.flatten())
        retained = storage_bytes(h + t[1:])
        corrections = []
        for i in range(len(self.model.layers)):
            a = h[i] if i == 0 else h[i].tanh()
            corrections.append(ridge(a, t[i+1] - h[i+1], self.forward_ridge))
        # Fail closed for invalid corrections before committing any layer.
        if not all(bool(d.isfinite().all()) for d in corrections):
            raise FloatingPointError('nonfinite correction')
        for layer, d in zip(self.model.layers, corrections):
            layer.weight.add_(d[:-1].T, alpha=self.update_rate)
            layer.bias.add_(d[-1], alpha=self.update_rate)
        return retained

    def discard_inverses(self):
        self.inverses.clear()


class Phase115Control:
    """Port of Phase 115 LocalPredictiveCoding at PHASE115_SOURCE.
    Same relaxation, energy backtracking, local analytic step and defaults.
    Shared ByteNetwork and corpus make comparison example/update matched.
    """
    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def errors(self, h):
        return [h[i+1] - self.model.predict(i, h[i]) for i in range(len(self.model.layers))]

    @torch.no_grad()
    def energy(self, h, y):
        return F.cross_entropy(h[-1], y) + sum(e.square().sum(-1).mean()*0.5 for e in self.errors(h))

    @torch.no_grad()
    def step(self, x, y):
        check_targets(x, y)
        y = y.flatten()
        h = self.model.states(x)
        energy = float(self.energy(h, y))
        if not math.isfinite(energy):
            raise FloatingPointError('nonfinite initial energy')
        for _ in range(20):
            e = self.errors(h)
            ds = [-e[i-1] + (e[i] @ self.model.layers[i].weight)*(1-h[i].tanh().square())
                  for i in range(1, len(h)-1)]
            ds.append(-e[-1] + F.one_hot(y, 256).to(h[-1]) - h[-1].softmax(-1))
            rate = 0.25
            for _ in range(16):
                trial = [h[0]] + [v+rate*d for v,d in zip(h[1:], ds)]
                value = float(self.energy(trial, y))
                if math.isfinite(value) and value <= energy:
                    h, energy = trial, value
                    break
                rate *= 0.5
        retained = storage_bytes(h)
        for i, layer in enumerate(self.model.layers):
            a = h[i] if i == 0 else h[i].tanh()
            e = h[i+1] - layer(a)
            n = a.shape[0]
            rate = min(0.5, n/(float(a.square().sum())+n))
            layer.weight.addmm_(e.T, a, alpha=rate/n)
            layer.bias.add_(e.mean(0), alpha=rate)
        # Preserve original post-update energy calculation in timed control.
        self.energy(h, y)
        return retained


TRAIN = (
    'The river runs through the old town. The birds sing in the morning.',
    'A small house stands near the river. The wind moves through the trees.',
    'We walk along the quiet road and watch the light on the water.',
    'Le café est près de la rivière. La lumière du matin est douce.',
    'El río pasa por la ciudad. Los pájaros cantan por la mañana.',
    'The garden grows in the rain. A child reads a book by the window.',
)
TEST = (
    'The birds fly over the river. A quiet morning begins in the town.',
    'La rivière traverse le village. Le café ouvre le matin.',
    'Los niños caminan cerca del río. La ciudad despierta temprano.',
)
ANCHOR = (
    'A sailor checks the weather before leaving the harbor.',
    'Please close the door and bring the blue notebook upstairs.',
    'Au printemps les fleurs poussent dans les champs.',
)


def encode(doc):
    t = torch.tensor(list(doc.encode('utf-8')), dtype=torch.long)
    return t[:-1].unsqueeze(0), t[1:].unsqueeze(0)


def corpus():
    return tuple([encode(s) for s in split] for split in (TRAIN, TEST, ANCHOR))


def windows(split):
    return {b[i:i+32] for s in split for b in [s.encode('utf-8')] for i in range(len(b)-31)}


def corpus_manifest():
    return {name: {'bytes': sum(len(s.encode('utf-8')) for s in split),
                   'sha256': hashlib.sha256(json.dumps(split, ensure_ascii=False,
                                  separators=(',', ':')).encode('utf-8')).hexdigest()}
            for name, split in [('train', TRAIN), ('heldout', TEST), ('anchor_proxy', ANCHOR)]}


@torch.no_grad()
def bpb(model, docs):
    loss = sum(float(F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction='sum')) for x,y in docs)
    return loss/(math.log(2)*sum(y.numel() for _,y in docs))


def bp_step(model, opt, x, y, measure=False):
    # The ONLY autograd/backward path; reference comparator, never used by DTP.
    opt.zero_grad(set_to_none=True)
    seen = {}
    excluded = {p.untyped_storage().data_ptr() for p in model.parameters()}
    def pack(t):
        s = t.untyped_storage()
        if s.data_ptr() not in excluded:
            seen[s.data_ptr()] = s.nbytes()
        return t
    if measure:
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            loss = F.cross_entropy(model.training_logits(x), y.flatten())
            loss.backward()
    else:
        F.cross_entropy(model.training_logits(x), y.flatten()).backward()
    opt.step()
    return sum(seen.values())


def benchmark(seeds=SEEDS, epochs=EPOCHS):
    train, test, anchor = corpus()
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        base = ByteNetwork()
        initial, anchor0 = bpb(base, test), bpb(base, anchor)
        models = {name: copy.deepcopy(base) for name in ('dtp', 'bp', 'pc')}
        dtp = TargetPropRidge(models['dtp'], seed=seed+1000)
        pc = Phase115Control(models['pc'])
        opt = torch.optim.SGD(models['bp'].parameters(), lr=0.5)
        steps = {'dtp': dtp.step, 'pc': pc.step,
                 'bp': lambda x,y: bp_step(models['bp'], opt, x, y)}
        elapsed = dict.fromkeys(steps, 0.0)
        n = epochs*len(train)
        for j in range(n):
            x,y = train[j % len(train)]
            # Rotate order to reduce systematic timing bias.
            order = tuple(steps)
            for name in order[j%3:] + order[:j%3]:
                start = time.perf_counter()
                steps[name](x,y)
                elapsed[name] += time.perf_counter()-start
        row = {'seed': seed, 'initial_bpb': initial, 'anchor_initial_bpb': anchor0}
        for name,m in models.items():
            row[name+'_bpb'] = bpb(m, test)
            row[name+'_anchor_delta'] = bpb(m, anchor)-anchor0
            row[name+'_ms'] = 1000*elapsed[name]/n
        rows.append(row)
    return rows


def memory_probe(depths=(2,4,8,16)):
    """Retained credit-assignment state, NOT equivalent peak activation memory.
    DTP counts forward states + target states; PC counts relaxed states;
    BP counts unique saved nonparameter storages (includes CE/labels).
    Separately report persistent inverse coefficients and solver workspace caveat.
    """
    x,y = corpus()[0][0]
    rows = []
    for depth in depths:
        torch.manual_seed(11)
        base = ByteNetwork(depth=depth)
        dtp = TargetPropRidge(copy.deepcopy(base), seed=1011)
        pc = Phase115Control(copy.deepcopy(base))
        bp = copy.deepcopy(base)
        opt = torch.optim.SGD(bp.parameters(), lr=0.5)
        d = dtp.step(x,y)
        rows.append(dict(depth=depth, dtp_retained_bytes=d,
                         dtp_inverse_bytes=storage_bytes(dtp.inverses.values()),
                         pc_retained_bytes=pc.step(x,y),
                         bp_saved_bytes=bp_step(bp,opt,x,y,measure=True)))
    return rows


@torch.no_grad()
def int8_pack(model):
    """Illustrative symmetric INT8 export; not the native Nexus codec."""
    result = {}
    for key, value in model.state_dict().items():
        scale = value.abs().max().clamp_min(1e-12)/127
        result[key] = (torch.round(value/scale).clamp(-127,127).to(torch.int8), scale)
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(json.dumps({'torch': torch.__version__, 'threads': torch.get_num_threads(),
                      'corpus': corpus_manifest(), 'seeds': benchmark(),
                      'memory': memory_probe()}, indent=2))
