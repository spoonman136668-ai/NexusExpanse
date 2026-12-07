"""Phase 111 standalone CPU reference; not a NexusExpanse runtime integration."""
import math
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F


class Layer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4*d),
                                nn.GELU(), nn.Linear(4*d, d))

    def forward(self, x, mask):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(
            b, t, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4)
        a = ((q @ k.transpose(-2, -1)) / math.sqrt(d//self.heads))
        a = a.masked_fill(mask, float('-inf')).softmax(-1)
        x = x + self.out((a @ v).transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class ByteLM(nn.Module):
    """Fixed context padding keeps CPU prefix arithmetic shapes identical.

    No KV implementation; no positional embeddings beyond causal ordering.
    """
    def __init__(self, d=32, heads=4, context=32):
        super().__init__()
        self.d, self.context = d, context
        self.embed = nn.Embedding(256, d)
        self.blocks = nn.ModuleList(nn.ModuleList(Layer(d, heads) for _ in range(4))
                                    for _ in range(4))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256))
        self.register_buffer('mask', torch.ones(context, context, dtype=torch.bool).triu(1),
                             persistent=False)

    def start(self, ids):
        if ids.ndim != 2 or not 0 < ids.shape[1] <= self.context:
            raise ValueError('expected [batch, 1..context] raw byte IDs')
        return self.embed(F.pad(ids, (0, self.context-ids.shape[1])))

    def block(self, index, h):
        for layer in self.blocks[index]:
            h = layer(h, self.mask)
        return h

    def forward(self, ids):
        h = self.start(ids)
        for i in range(4):
            h = self.block(i, h)
        return self.head(h)[:, :ids.shape[1]]

    def groups(self):
        return [list(self.embed.parameters()) + list(self.blocks[0].parameters()),
                *[list(b.parameters()) for b in self.blocks[1:3]],
                list(self.blocks[3].parameters()) + list(self.head.parameters())]


def ce(logits, target):
    return F.cross_entropy(logits.reshape(-1, 256), target.reshape(-1))


class Trainer:
    """Exclusive optimizer ownership; local mode intentionally uses stale boundaries.

    Exit heads live here, never in ByteLM/state_dict or its inference call graph.
    No donor or external model is accepted by this API.
    """
    def __init__(self, model, enabled=False, lr=0.002):
        self.model, self.enabled = model, enabled
        self.donor_forward_calls = 0
        self.exits = nn.ModuleList()
        if enabled:
            p = next(model.parameters())
            self.exits.extend(nn.Sequential(nn.LayerNorm(model.d), nn.Linear(model.d, 256))
                              for _ in range(3))
            self.exits.to(device=p.device, dtype=p.dtype)
            groups = model.groups()
            for i, exit_head in enumerate(self.exits):
                groups[i] += list(exit_head.parameters())
            self.optimizers = [torch.optim.AdamW(g, lr=lr) for g in groups]
        else:
            self.optimizers = [torch.optim.AdamW(model.parameters(), lr=lr)]

    def step(self, ids, targets, audit=None):
        self.model.train()
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)
        if not self.enabled:
            loss = ce(self.model(ids), targets)
            loss.backward()
            if audit is not None:
                audit(3, self.model, self.exits)
            self.optimizers[0].step()
            self.optimizers[0].zero_grad(set_to_none=True)
            return [loss.detach().item()]
        h = self.model.start(ids)
        losses = []
        for i, opt in enumerate(self.optimizers):
            h = self.model.block(i, h)
            head = self.exits[i] if i < 3 else self.model.head
            loss = ce(head(h)[:, :ids.shape[1]], targets)
            # Detach BEFORE updating weights; the next block receives pre-step values.
            boundary = h.detach()
            loss.backward()
            if audit is not None:
                audit(i, self.model, self.exits)
            losses.append(loss.detach().item())
            del h, loss
            opt.step()
            opt.zero_grad(set_to_none=True)
            h = boundary
        return losses


def storage_key(t):
    s = t.untyped_storage()
    return (str(t.device), s.data_ptr(), s.nbytes())


class SavedPeak:
    """Peak live unique saved storage, excluding persistent params/buffers.

    Pack holders release on autograd graph release, not on unpack. Views are
    deduplicated. Counts saved inputs/targets too; excludes optimizer and grads.
    Not allocator peak or CUDA VRAM. Intended for single-thread eager autograd.
    """
    class Holder:
        def __init__(self, meter, tensor):
            self.meter, self.tensor = meter, tensor.detach()
            self.key = storage_key(tensor)
            meter.add(self.key)

        def __del__(self):
            self.meter.remove(self.key)

    def __init__(self, *modules):
        self.excluded = {storage_key(t) for m in modules
                         for t in (*m.parameters(), *m.buffers())}
        self.refs = Counter()
        self.live = self.peak = 0

    def add(self, key):
        if key not in self.excluded:
            if not self.refs[key]:
                self.live += key[2]
                self.peak = max(self.peak, self.live)
            self.refs[key] += 1

    def remove(self, key):
        if key not in self.excluded:
            self.refs[key] -= 1
            if not self.refs[key]:
                self.live -= key[2]
                del self.refs[key]

    def hooks(self):
        return torch.autograd.graph.saved_tensors_hooks(
            lambda t: self.Holder(self, t), lambda holder: holder.tensor)


def pack_int8(model):
    """Reference symmetric per-tensor codec; not the production Nexus codec."""
    payload = {}
    for name, t in model.state_dict().items():
        t = t.detach().cpu().float()
        scale = t.abs().max()/127
        if scale == 0:
            scale = torch.tensor(1., dtype=torch.float32)
        payload[name] = (torch.round(t/scale).clamp(-127, 127).to(torch.int8), scale)
    return payload


def load_int8(model, payload):
    model.load_state_dict({k: q.float()*s for k, (q, s) in payload.items()}, strict=True)
    return model
