"""Phase 121: training-side curriculum and bounded byte-classifier pilot."""
from dataclasses import dataclass
import random
import math
import hashlib
import torch
from torch import nn

DOMAINS = ('string', 'code', 'parse', 'bracket', 'json', 'logic', 'math')
RESTRICTED = frozenset(('bracket', 'json', 'logic', 'math'))
SEEDS = (11, 23, 37, 53, 71)

@dataclass(frozen=True)
class Task:
    domain: str
    level: int
    prompt: bytes
    answer: int

    @property
    def wire(self):
        return self.prompt + b'\n' + bytes([self.answer]) + b'\n'


def generate(domain, level, rng):
    """All tasks are short raw ASCII (a strict UTF-8 subset); answer one byte."""
    if domain not in DOMAINS or not 1 <= level <= 10:
        raise ValueError('domain/level')
    n = level + 2
    s = ''.join(rng.choice('abcd') for _ in range(n))
    if domain == 'string':
        p, a = 'rev:' + s, s[-1]
    elif domain == 'code':
        p, a = "x='" + s + "';x[-2]", s[-2]
    elif domain == 'parse':
        p, a = 'field:' + s[:-1] + '=' + s[-1], s[-1]
    elif domain == 'bracket':
        opens = ''.join(rng.choice('([{') for _ in range(n))
        close = opens.translate(str.maketrans('([{', ')]}'))[::-1]
        valid = rng.randrange(2)
        if not valid:
            i = rng.randrange(n)
            close = close[:i] + rng.choice([c for c in ')]}' if c != close[i]]) + close[i+1:]
        p, a = 'b:' + opens + close, str(valid)
    elif domain == 'json':
        # Single JSON string; invalid arm removes the closing quote.
        # Preserve actual payload length and include explicit grammar prefix.
        valid = rng.randrange(2)
        p, a = 'j:"' + s + ('"' if valid else '!'), str(valid)
    elif domain == 'logic':
        # Chain of truth-preserving (a,c) or negating (b,d) implications.
        p, a = 'T:' + s, str(1 ^ (sum(c in 'bd' for c in s) % 2))
    else:
        digits = ''.join(str(rng.randrange(10)) for _ in range(n))
        p, a = 'sum10:' + digits, str(sum(map(int, digits)) % 10)
    return Task(domain, level, p.encode('ascii'), ord(a))


class Budget:
    """Prefix-safe integer accounting for both episodes and actual wire bytes."""
    def __init__(self):
        self.count = self.restricted = self.bytes = self.restricted_bytes = 0

    def allows(self, task):
        r = int(task.domain in RESTRICTED)
        b = len(task.wire)
        return (100*(self.restricted+r) <= 15*(self.count+1)
                and 100*(self.restricted_bytes+r*b) <= 15*(self.bytes+b))

    def add(self, task):
        if not self.allows(task):
            raise ValueError('restricted budget exceeded')
        self.count += 1
        self.bytes += len(task.wire)
        if task.domain in RESTRICTED:
            self.restricted += 1
            self.restricted_bytes += len(task.wire)


@dataclass
class Estimate:
    rate: float = 0.0
    progress: float = 0.0
    observations: int = 0


class ZPDCurriculumController:
    def __init__(self, seed, max_level=10, alpha=0.2, warmup=8, strict=False):
        if not 1 <= max_level <= 10 or not 0 < alpha <= 1 or warmup < 1:
            raise ValueError('invalid controller settings')
        self.rng = random.Random(seed)
        self.max_level, self.alpha, self.warmup = max_level, alpha, warmup
        self.strict = strict
        self.level = dict.fromkeys(DOMAINS, 1)
        self.stats = {(d,l): Estimate() for d in DOMAINS for l in range(1,max_level+1)}
        self.visits = dict.fromkeys(DOMAINS, 0)
        self.frontier = self.fallback = 0

    def in_band(self, d, l):
        s = self.stats[d,l]
        return s.observations >= self.warmup and 0.4 <= s.rate <= 0.7

    def observe(self, tasks, passes):
        if len(tasks) != len(passes):
            raise ValueError('observation length mismatch')
        grouped = {}
        for t, p in zip(tasks, passes):
            if p not in (0, 1):
                raise ValueError('binary pass required')
            grouped.setdefault((t.domain,t.level), []).append(p)
        for (d,l), ps in grouped.items():
            s = self.stats[d,l]
            old = s.rate
            for p in ps:
                s.rate = p if s.observations == 0 else (1-self.alpha)*s.rate+self.alpha*p
                s.observations += 1
            s.progress = abs(s.rate-old)
            if l == self.level[d]:
                self.visits[d] += len(ps)
                if self.visits[d] >= self.warmup:
                    nxt = min(self.max_level,l+1) if s.rate > .7 else max(1,l-1) if s.rate < .4 else l
                    if nxt != l:
                        self.level[d], self.visits[d] = nxt, 0

    def choose(self, candidates, budget):
        eligible = [t for t in candidates if budget.allows(t)]
        if not eligible:
            raise RuntimeError('no budget-feasible task')
        front = [t for t in eligible if self.in_band(t.domain,t.level)]
        if not front and self.strict:
            raise RuntimeError('no measured feasible frontier; calibrate separately')
        pool = front or eligible
        weights = [0.02+self.stats[t.domain,t.level].progress for t in pool]
        task = self.rng.choices(pool, weights=weights, k=1)[0]
        self.frontier += bool(front)
        self.fallback += not bool(front)
        budget.add(task)
        return task


class BytePilot(nn.Module):
    """Fixed one-byte readout; curriculum is not a model component."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, 12)
        self.net = nn.Sequential(nn.Linear(30*12,64), nn.Tanh(), nn.Linear(64,256))

    def forward(self, x, mask):
        return self.net((self.emb(x)*mask.unsqueeze(-1)).flatten(1))


def batch(tasks):
    x = torch.zeros((len(tasks),30), dtype=torch.long)
    mask = torch.zeros_like(x, dtype=torch.bool)
    for i,t in enumerate(tasks):
        if len(t.prompt)>30:
            raise ValueError('prompt too long')
        x[i,:len(t.prompt)] = torch.tensor(list(t.prompt))
        mask[i,:len(t.prompt)] = True
    return x, mask, torch.tensor([t.answer for t in tasks])


def heldout():
    rng = random.Random(92121)
    out = []
    for d in DOMAINS:
        for l in (9,10):
            seen = set()
            while len(seen)<32:
                t = generate(d,l,rng)
                if t.prompt not in seen:
                    seen.add(t.prompt)
                    out.append(t)
    return out


def windows(data):
    return {bytes(data[i:i+32]) for i in range(len(data)-31)}


@torch.no_grad()
def score(model, tasks):
    x,m,y = batch(tasks)
    good = (model(x,m).argmax(-1)==y).float()
    return float(good.mean())


def run(seed, arm, steps=120, size=24):
    if arm not in ('uniform','fixed','adaptive'):
        raise ValueError('arm')
    torch.manual_seed(seed)
    model = BytePilot()
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    data_rng = random.Random(seed+10000)
    schedule_rng = random.Random(seed+20000)
    ctl = ZPDCurriculumController(seed+20000, max_level=8)
    budget = Budget()
    eval_tasks = heldout()
    eval_ids = {t.prompt for t in eval_tasks}
    stream = bytearray()
    eval_stream = b''.join(t.wire for t in eval_tasks)
    curve = [score(model,eval_tasks)]
    for step in range(steps):
        tasks = []
        for _ in range(size):
            # Generate all domain/level options from matched content RNG streams.
            options = {(d,l): generate(d,l,data_rng) for d in DOMAINS for l in range(1,9)}
            if arm == 'adaptive':
                candidates = [options[d,ctl.level[d]] for d in DOMAINS]
                t = ctl.choose(candidates,budget)
            else:
                l = schedule_rng.randint(1,8) if arm=='uniform' else 1+min(7,8*step//steps)
                candidates = [options[d,l] for d in DOMAINS if budget.allows(options[d,l])]
                t = schedule_rng.choice(candidates)
                budget.add(t)
            if t.prompt in eval_ids:
                raise AssertionError('task leakage')
            stream.extend(t.wire)
            tasks.append(t)
        x,m,y = batch(tasks)
        opt.zero_grad(set_to_none=True)
        logits = model(x,m)
        if arm=='adaptive':
            ctl.observe(tasks,(logits.detach().argmax(-1)==y).int().tolist())
        nn.functional.cross_entropy(logits,y).backward()
        opt.step()
        if (step+1) % (steps//3) == 0 or step+1==steps:
            curve.append(score(model,eval_tasks))
    overlap = len(windows(stream) & windows(eval_stream))
    if overlap:
        raise AssertionError(f'32-byte leakage: {overlap}')
    return dict(seed=seed,arm=arm,curve=curve,final=curve[-1],
                auc=(sum(curve)-.5*(curve[0]+curve[-1]))/(len(curve)-1),
                episodes=budget.count,bytes=budget.bytes,
                math_share=budget.restricted/budget.count,
                math_byte_share=budget.restricted_bytes/budget.bytes,
                frontier=ctl.frontier/budget.count if arm=='adaptive' else None,
                overlap=overlap,train_sha256=hashlib.sha256(stream).hexdigest(),
                eval_sha256=hashlib.sha256(eval_stream).hexdigest())
