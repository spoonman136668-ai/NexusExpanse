"""Phase 110 reference implementation; FP32, deterministic, first-order only.
No tokenizer, donor, dropout, or extra decode cache. Not a production kernel.
"""
import math
import torch
from torch import nn
from torch.autograd.function import once_differentiable


def positionwise(module, x):
    # Same arithmetic shapes regardless of sequence length (strict prefix test).
    return torch.stack([module(x[:, t]) for t in range(x.size(1))], dim=1)


class CausalAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("half width must divide by head count")
        self.heads, self.dim = heads, width // heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def project(self, x):
        b, t, _ = x.shape
        qkv = positionwise(self.qkv, positionwise(self.norm, x))
        return qkv.reshape(b, t, 3, self.heads, self.dim).permute(2, 0, 3, 1, 4).unbind(0)

    def attend(self, q, k, v):
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.dim)
        a = scores.softmax(dim=-1) @ v
        return self.out(a.squeeze(2).reshape(q.size(0), -1))

    def forward(self, x):
        q, k, v = self.project(x)
        return torch.stack([self.attend(q[:, :, t:t+1], k[:, :, :t+1].contiguous(),
                                      v[:, :, :t+1].contiguous())
                            for t in range(x.size(1))], dim=1)

    def step(self, x, cache):
        q, k, v = self.project(x)
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        return self.attend(q, k.contiguous(), v.contiguous()).unsqueeze(1), (k.contiguous(), v.contiguous())


class CouplingBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.f = CausalAttention(width, heads)
        self.g = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                               nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x1, x2):
        y1 = x1 + self.f(x2)
        return y1, x2 + positionwise(self.g, y1)

    def step(self, x1, x2, cache):
        f, cache = self.f.step(x2, cache)
        y1 = x1 + f
        return y1, x2 + positionwise(self.g, y1), cache


class _ReversibleStack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, blocks, *params):
        ctx.blocks = blocks
        ctx.versions = tuple(p._version for p in params)
        x1, x2 = x.chunk(2, dim=-1)
        for block in blocks:
            x1, x2 = block(x1, x2)
        y = torch.cat((x1, x2), dim=-1)
        # Parameters are existing model storage, not saved layer activations.
        ctx.save_for_backward(y, *params)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        y, *params = ctx.saved_tensors
        if any(p._version != v for p, v in zip(params, ctx.versions)):
            raise RuntimeError("parameters changed between forward and backward")
        # Use the original module parameters for local VJPs, even under saved hooks.
        original = tuple(p for b in ctx.blocks for p in b.parameters())
        if any(p._version != v for p, v in zip(original, ctx.versions)):
            raise RuntimeError("parameters changed between forward and backward")
        y1, y2 = y.detach().chunk(2, dim=-1)
        dy1, dy2 = dy.chunk(2, dim=-1)
        grads = {}
        for block in reversed(ctx.blocks):
            # G VJP and inversion. No graph survives into the next block.
            with torch.enable_grad():
                a = y1.detach().requires_grad_(True)
                gp = tuple(p for p in block.g.parameters() if p.requires_grad)
                g = positionwise(block.g, a)
                dg = torch.autograd.grad(g, (a, *gp), dy2)
            with torch.no_grad():
                x2 = y2 - g.detach()
                dx1 = dy1 + dg[0]
            grads.update(zip(map(id, gp), dg[1:]))
            del a, g, dg
            with torch.enable_grad():
                b = x2.detach().requires_grad_(True)
                fp = tuple(p for p in block.f.parameters() if p.requires_grad)
                f = block.f(b)
                df = torch.autograd.grad(f, (b, *fp), dx1)
            with torch.no_grad():
                x1 = y1 - f.detach()
                dx2 = dy2 + df[0]
            grads.update(zip(map(id, fp), df[1:]))
            del b, f, df
            y1, y2, dy1, dy2 = x1, x2, dx1, dx2
        return torch.cat((dy1, dy2), dim=-1), None, *(grads.get(id(p)) for p in original)


class ReversibleTransformer(nn.Module):
    """Same coupling architecture with ordinary or reversible autograd."""
    donor_forward_calls = 0

    def __init__(self, width=32, heads=2, depth=4):
        super().__init__()
        if min(width, heads, depth) < 1 or width % 2 or (width // 2) % heads:
            raise ValueError("positive depth and even width divisible by 2*heads required")
        self.width = width
        self.embed = nn.Embedding(256, width)
        self.blocks = nn.ModuleList([CouplingBlock(width // 2, heads) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256))

    def hidden(self, x, reversible=True):
        if x.ndim != 3 or x.size(1) == 0 or x.size(-1) != self.width:
            raise ValueError("expected nonempty [batch,time,width]")
        if reversible and torch.is_grad_enabled():
            params = tuple(self.blocks.parameters())
            if x.dtype != torch.float32 or any(p.dtype != torch.float32 for p in params):
                raise ValueError("reversible training supports FP32 only")
            if torch.is_autocast_enabled(x.device.type):
                raise ValueError("reversible training does not support autocast")
            if len({id(p) for b in self.blocks for p in b.parameters()}) != sum(len(tuple(b.parameters())) for b in self.blocks):
                raise ValueError("shared coupling parameters unsupported")
            return _ReversibleStack.apply(x, self.blocks, *params)
        a, b = x.chunk(2, dim=-1)
        for block in self.blocks:
            a, b = block(a, b)
        return torch.cat((a, b), dim=-1)

    def forward(self, byte_ids, reversible=True):
        return positionwise(self.head, self.hidden(self.embed(byte_ids), reversible))

    @torch.no_grad()
    def step(self, byte_ids, cache=None):
        if self.training or byte_ids.ndim != 2 or byte_ids.size(1) != 1:
            raise ValueError("step requires eval mode and [batch,1] bytes")
        if cache is None:
            cache = (None,) * len(self.blocks)
        if len(cache) != len(self.blocks):
            raise ValueError("wrong cache depth")
        a, b = self.embed(byte_ids).chunk(2, dim=-1)
        result = []
        for block, past in zip(self.blocks, cache):
            a, b, kv = block.step(a, b, past)
            result.append(kv)
        return positionwise(self.head, torch.cat((a, b), dim=-1)), tuple(result)


def cache_bytes(cache):
    return sum(t.numel() * t.element_size() for pair in cache for t in pair)


def pack_int8(model):
    """Reference symmetric per-tensor INT8; snapshot parity, not lossless FP32."""
    result = {}
    for name, tensor in model.state_dict().items():
        t = tensor.detach().cpu().float().contiguous()
        if not torch.isfinite(t).all():
            raise ValueError("nonfinite snapshot")
        scale = t.abs().max() / 127
        if scale == 0:
            scale = torch.ones_like(scale)
        result[name] = ((t / scale).round().clamp(-127, 127).to(torch.int8), scale)
    return result


def load_int8(model, packed):
    model.load_state_dict({name: q.float() * scale for name, (q, scale) in packed.items()}, strict=True)
