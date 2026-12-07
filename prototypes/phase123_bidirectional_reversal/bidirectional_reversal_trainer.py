"""Standalone Phase 123. Raw bytes; direction is out-of-band, never a token."""
import math
import random
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

FWD, REV = 0, 1
SEEDS = (11, 23, 37, 53, 71)
STEPS = 400


def raw(text):
    return torch.tensor(list(text.encode('utf-8')), dtype=torch.long)


def reverse_segments(text, separator=' '):
    if not separator:
        raise ValueError('empty separator')
    return separator.join(reversed(text.split(separator)))


@dataclass(frozen=True)
class Fact:
    a: str
    relation: str
    b: str

    def query(self, direction):
        if direction not in (FWD, REV):
            raise ValueError('direction')
        # The same relation label denotes inverse traversal in REV mode.
        left, right = (self.a, self.b) if direction == FWD else (self.b, self.a)
        return left + ' ' + self.relation + ' ', right + '\n'

    def view(self, direction):
        return ''.join(self.query(direction))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.n2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind()
        # Fixed-size padded attention makes prefix comparisons use identical
        # shapes and kernels. No future values enter any visible attention row.
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.n2(x))


class ByteBrain(nn.Module):
    def __init__(self, width=32, depth=2, heads=4, context=40, enabled=True):
        super().__init__()
        self.width, self.depth, self.context = width, depth, context
        self.enabled = enabled
        self.embedding = nn.Embedding(256, width)
        self.position = nn.Parameter(torch.randn(context, width) * .02)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(depth)))
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, 256)
        # FWD row is fixed at zero by never using it in the computation.
        # Both rows are zero-init; only REV participates in gradient updates.
        self.direction = nn.Embedding(2, width) if enabled else None
        if self.direction is not None:
            nn.init.zeros_(self.direction.weight)

    def forward(self, x, direction=FWD):
        if direction not in (FWD, REV):
            raise ValueError('direction')
        if x.ndim != 2 or not 0 < x.shape[1] <= self.context:
            raise ValueError('expected [batch, time] within context')
        t = x.shape[1]
        x = F.pad(x, (0, self.context - t), value=0)
        h = self.embedding(x) + self.position
        if self.enabled and direction == REV:
            h = h + self.direction.weight[REV]
        return self.readout(self.norm(self.blocks(h)))[:, :t]

    def kv_bytes(self, batch, length, dtype=torch.float32):
        # Structural budget for standard MHA, not an implemented cache.
        return 2 * self.depth * batch * length * self.width * torch.empty((), dtype=dtype).element_size()


def int8_pack(model):
    """Symmetric per-tensor codec; round-trip means payload parity, not FP32 parity."""
    result = {}
    for name, w in model.state_dict().items():
        w = w.detach().cpu().float()
        scale = (w.abs().max() / 127).clamp_min(torch.finfo(torch.float32).tiny)
        result[name] = ((w / scale).round().clamp(-127, 127).to(torch.int8), scale)
    return result


def int8_load(model, payload):
    model.load_state_dict({k: q.float() * s for k, (q, s) in payload.items()}, strict=True)


def make_facts(seed):
    rng = random.Random(seed)
    # Random one-to-one arbitrary associations, no shared inverse rule.
    a = rng.sample([f'a{i:02d}' for i in range(90)], 24)
    b = rng.sample([f'b{i:02d}' for i in range(90)], 24)
    return [Fact(x, 'links', y) for x, y in zip(a, b)]


PROSE_TRAIN = ('A quiet river runs.\n', 'The wind moves leaves.\n', 'Birds return at dawn.\n')
CODE_TRAIN = ('def f(x): return x\n', 'for x in xs: print(x)\n', 'a = list(items)\n')
PROSE_TEST = ('The river flows east.\n', 'A bird sings at dusk.\n')
CODE_TEST = ('def g(y): return y\n', 'for z in zs: print(z)\n')
ANCHOR = ('Anchor words stay put.\n', 'return value or None\n')


def batch_loss(model, texts, direction):
    # Pad only after complete UTF-8 sequences. Ignore padded labels.
    seq = [raw(t) for t in texts]
    n = max(map(len, seq)) - 1
    x = torch.zeros((len(seq), n), dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, s in enumerate(seq):
        x[i, :len(s)-1] = s[:-1]
        y[i, :len(s)-1] = s[1:]
    return F.cross_entropy(model(x, direction).reshape(-1, 256), y.flatten(), ignore_index=-100)


@torch.no_grad()
def bpb(model, texts):
    total, count = 0., 0
    for text in texts:
        n = len(text.encode('utf-8')) - 1
        total += float(batch_loss(model, [text], FWD)) * n
        count += n
    return total / count / math.log(2)


@torch.no_grad()
def recall(model, facts, direction, *, channel=None):
    # Greedy free-running decode, no teacher forcing. All fixture queries
    # have equal byte length, as do answers including the newline terminator.
    pairs = [f.query(direction) for f in facts]
    x = torch.stack([raw(q) for q, _ in pairs])
    truth = torch.stack([raw(a) for _, a in pairs])
    initial = x.shape[1]
    for _ in range(truth.shape[1]):
        next_byte = model(x, direction if channel is None else channel)[:, -1].argmax(-1)
        x = torch.cat((x, next_byte[:, None]), dim=1)
    return float((x[:, initial:] == truth).all(1).float().mean())


def schedule(seed, steps=STEPS):
    if steps % 20:
        raise ValueError('steps must be divisible by 20')
    rng = random.Random(seed)
    out = []
    for _ in range(steps // 20):
        block = [REV] * 3 + [FWD] * 17
        rng.shuffle(block)
        out.extend(block)
    return out


def benchmark(seed, steps=STEPS):
    """Matched steps/initialization/data sampling; 16 seen facts, 8 forward-only controls.

    The treated reverse queries are trained examples, not unseen facts.
    Reverse holdout is the actual reversal-curse generalization test.
    """
    facts = make_facts(seed)
    exposed, held = facts[:16], facts[16:]
    rng = random.Random(seed + 1000)
    directions = schedule(seed, steps)
    plan = []
    for direction in directions:
        # REV slots use same fact identities in both arms; FWD slots cover all.
        pool = exposed if direction == REV else facts
        chosen = rng.choices(pool, k=8)
        # Match token budget: the fact views have equal byte length.
        plan.append((direction, chosen, rng.choice(PROSE_TRAIN), rng.choice(CODE_TRAIN)))
    results = {}
    for name in ('control', 'symmetric'):
        torch.manual_seed(seed)
        model = ByteBrain()
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=0.)
        rev_batches = 0
        for step, (slot, chosen, prose, code) in enumerate(plan):
            direction = slot if name == 'symmetric' else FWD
            rev_batches += int(direction == REV)
            texts = [f.view(direction) for f in chosen]
            # Mixed prose/code in FWD slots in both arms, and the matched
            # REV slots omit general text in BOTH arms to equalize data.
            if slot == FWD:
                texts += [prose, code]
            opt.zero_grad(set_to_none=True)
            loss = batch_loss(model, texts, direction)
            loss.backward()
            opt.step()
        model.eval()
        results[name] = dict(forward=recall(model, facts, FWD),
                             reverse_exposed=recall(model, exposed, REV, channel=REV if name == 'symmetric' else FWD),
                             reverse_held=recall(model, held, REV, channel=REV if name == 'symmetric' else FWD),
                             reverse_held_fwd=recall(model, held, REV, channel=FWD),
                             prose_bpb=bpb(model, PROSE_TEST), code_bpb=bpb(model, CODE_TEST),
                             anchor_proxy_bpb=bpb(model, ANCHOR), reverse_batches=rev_batches,
                             steps=steps, math_share=0., donor_forward_calls=0)
    return results
