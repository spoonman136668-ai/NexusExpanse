"""Phase 115: raw-byte next-byte MLP, analytic local predictive coding.
No autograd in the PC path. Backprop is a separate experimental control.
"""
import math
import time
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


class ByteNetwork(nn.Module):
    """Causal byte-window MLP; no cache, embedding table, or training-only weights."""
    def __init__(self, width=48, depth=3, context=4):
        super().__init__()
        if min(width, depth, context) < 1:
            raise ValueError('positive dimensions required')
        self.context = context
        dims = [context * 256] + [width] * (depth - 1) + [256]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))

    def features(self, x):
        if x.ndim != 2 or x.dtype != torch.long or x.shape[1] == 0:
            raise ValueError('expected nonempty [batch,time] int64 bytes')
        if bool(((x < 0) | (x > 255)).any()):
            raise ValueError('byte outside 0..255')
        # Padding has all-zero features, distinct from byte 0.
        p = F.pad(x, (self.context - 1, 0), value=256)
        w = p.unfold(1, self.context, 1)
        return F.one_hot(w, 257)[..., :256].flatten(-2).to(self.layers[0].weight.dtype)

    def forward(self, x):
        h = self.features(x)
        for i, layer in enumerate(self.layers):
            h = layer(h if i == 0 else h.tanh())
        return h

    def predict(self, i, h):
        return self.layers[i](h if i == 0 else h.tanh())


@dataclass(frozen=True)
class Relaxation:
    energies: tuple
    accepted: int
    state_bytes: int
    weight_energy_before: float
    weight_energy_after: float


class LocalPredictiveCoding:
    """E = mean over positions of CE + sum of half squared local residuals.
    Simultaneous relaxation with an energy acceptance check; no global gradient.
    The scalar acceptance check is global, so not a fully decentralized system.
    """
    def __init__(self, model, steps=20, latent_lr=0.25, weight_lr=0.5):
        if steps < 1 or not all(math.isfinite(x) and x > 0 for x in (latent_lr, weight_lr)):
            raise ValueError('invalid learning configuration')
        self.model = model
        self.steps, self.latent_lr, self.weight_lr = steps, latent_lr, weight_lr

    @torch.no_grad()
    def initialize(self, x):
        states = [self.model.features(x).flatten(0, 1)]
        for i in range(len(self.model.layers)):
            states.append(self.model.predict(i, states[-1]))
        return states

    @torch.no_grad()
    def errors(self, h):
        return [h[i+1] - self.model.predict(i, h[i]) for i in range(len(self.model.layers))]

    @torch.no_grad()
    def energy(self, h, y):
        return F.cross_entropy(h[-1], y) + sum(e.square().sum(-1).mean() * 0.5 for e in self.errors(h))

    @torch.no_grad()
    def directions(self, h, y):
        e = self.errors(h)
        # Negative local gradient, scaled by number of positions for per-row steps.
        ds = []
        for i in range(1, len(h)-1):
            downstream = e[i] @ self.model.layers[i].weight
            ds.append(-e[i-1] + downstream * (1 - h[i].tanh().square()))
        target = F.one_hot(y, 256).to(h[-1].dtype)
        ds.append(-e[-1] + target - h[-1].softmax(-1))
        return ds

    @torch.no_grad()
    def relax(self, x, y):
        if y.shape != x.shape or y.dtype != torch.long or bool(((y < 0) | (y > 255)).any()):
            raise ValueError('invalid byte targets')
        y = y.flatten()
        h = self.initialize(x)
        energies = [float(self.energy(h, y))]
        if not math.isfinite(energies[0]):
            raise FloatingPointError('nonfinite initial energy')
        accepted = 0
        for _ in range(self.steps):
            ds = self.directions(h, y)
            rate = self.latent_lr
            for _ in range(16):
                trial = [h[0]] + [v + rate*d for v, d in zip(h[1:], ds)]
                value = float(self.energy(trial, y))
                if math.isfinite(value) and value <= energies[-1]:
                    h = trial
                    accepted += int(value < energies[-1])
                    break
                rate *= 0.5
            else:
                value = energies[-1]
            energies.append(value)
        return h, tuple(energies), accepted

    @torch.no_grad()
    def step(self, x, y):
        if any(p.grad is not None for p in self.model.parameters()):
            raise ValueError('PC requires no existing gradient buffers')
        h, energies, accepted = self.relax(x, y)
        # With h fixed, each layer minimizes its own quadratic error independently.
        # The analytic step cap is 1 / ||[activation, 1]||_F^2 (mean-scaled).
        # No inter-layer gradient or optimizer state is formed.
        for i, layer in enumerate(self.model.layers):
            a = h[i] if i == 0 else h[i].tanh()
            e = h[i+1] - layer(a)
            n = a.shape[0]
            cap = n / (float(a.square().sum()) + n)
            rate = min(self.weight_lr, cap)
            layer.weight.addmm_(e.T, a, alpha=rate/n)
            layer.bias.add_(e.mean(0), alpha=rate)
        end = float(self.energy(h, y.flatten()))
        return Relaxation(energies, accepted, sum(t.numel()*t.element_size() for t in h), energies[-1], end)


def corpus():
    """Disjoint authored UTF-8 documents; intentionally small sanity benchmark."""
    train = ["The river runs through the old town. The birds sing in the morning.",
             "A small house stands near the river. The wind moves through the trees.",
             "We walk along the quiet road and watch the light on the water.",
             "Le café est près de la rivière. La lumière du matin est douce.",
             "El río pasa por la ciudad. Los pájaros cantan por la mañana.",
             "The garden grows in the rain. A child reads a book by the window."]
    test = ["The birds fly over the river. A quiet morning begins in the town.",
            "La rivière traverse le village. Le café ouvre le matin.",
            "Los niños caminan cerca del río. La ciudad despierta temprano."]
    def encode(doc):
        t = torch.tensor(list(doc.encode('utf-8')), dtype=torch.long)
        return t[:-1].unsqueeze(0), t[1:].unsqueeze(0)
    return [encode(s) for s in train], [encode(s) for s in test]


@torch.no_grad()
def bpb(model, docs):
    total = sum(float(F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction='sum')) for x,y in docs)
    return total / (math.log(2)*sum(y.numel() for _,y in docs))


def benchmark(seeds=(11, 22, 33, 44, 55), epochs=16):
    """Same initialization, examples, order, steps and SGD family; not FLOP matched."""
    import copy
    train, test = corpus()
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        base = ByteNetwork()
        pc, bp = copy.deepcopy(base), copy.deepcopy(base)
        trainer = LocalPredictiveCoding(pc)
        opt = torch.optim.SGD(bp.parameters(), lr=0.5)
        initial = bpb(base, test)
        pc_time = bp_time = 0.0
        for _ in range(epochs):
            for x,y in train:
                t = time.perf_counter()
                trainer.step(x,y)
                pc_time += time.perf_counter()-t
                t = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(bp(x).flatten(0,1), y.flatten()).backward()
                opt.step()
                bp_time += time.perf_counter()-t
        n = epochs*len(train)
        rows.append(dict(seed=seed, initial_bpb=initial, pc_bpb=bpb(pc,test), bp_bpb=bpb(bp,test),
                         pc_ms=1000*pc_time/n, bp_ms=1000*bp_time/n))
    return rows


def memory_probe(depths=(2,4,8,16)):
    """PC explicit latent bytes vs BP saved nonparameter tensor storage.
    These are component measurements, NOT equivalent peak activation memory.
    """
    x,y = corpus()[0][0]
    rows = []
    for depth in depths:
        model = ByteNetwork(depth=depth)
        trainer = LocalPredictiveCoding(model)
        result = trainer.step(x,y)
        seen = {}
        param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
        def pack(t):
            s = t.untyped_storage()
            if s.data_ptr() not in param_ptrs:
                seen[s.data_ptr()] = s.nbytes()
            return t
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t:t):
            F.cross_entropy(model(x).flatten(0,1), y.flatten()).backward()
        rows.append(dict(depth=depth, pc_latent_bytes=result.state_bytes, bp_saved_bytes=sum(seen.values())))
    return rows


if __name__ == '__main__':
    import json
    torch.set_num_threads(1)
    print(json.dumps(dict(seeds=benchmark(), memory=memory_probe()), indent=2))
