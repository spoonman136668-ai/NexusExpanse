"""Standalone CPU qualification. Synthetic target, NOT Nexus qualification."""
import io
import json
import math
import time
import torch
from torch import nn
import pytest
from l16_multibyte_draft_head import ConditionalDraft, decode, distribution, reject_or_accept


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TinyTarget(nn.Module):
    """Frozen synthetic causal target with a 16-byte cycle and prefix state.

    Exact dyadic arithmetic makes block/single comparisons meaningful. Not a
    transformer, not Layer 16, not a proxy for Nexus speed or generalization.
    """
    def __init__(self, seed):
        super().__init__()
        self.embedding = nn.Embedding(256, 32)
        self.lm_head = nn.Linear(32, 256, bias=False)
        g = torch.Generator().manual_seed(seed)
        cycle = torch.randperm(16, generator=g)
        with torch.no_grad():
            self.embedding.weight.zero_()
            idx = torch.arange(256)
            self.embedding.weight[idx, idx % 16] = 1
            self.embedding.weight[:, -1] = (idx % 2) * 2 - 1
            self.lm_head.weight.zero_()
            for a, b in zip(cycle, cycle.roll(-1)):
                self.lm_head.weight[32+b, a] = 4
            self.lm_head.weight[:, -1] = (idx % 3 - 1) / 64

    def hidden(self, e, prior=0):
        h = e * 4
        h[..., -1] = e[..., -1].cumsum(dim=-1) + prior
        return h

    def forward(self, ids):
        h = self.hidden(self.embedding(ids))
        return h, self.lm_head(h)


class Session:
    """Fixed capacity synthetic K/V buffers; no speculative allocation."""
    def __init__(self, model, capacity):
        self.model = model
        self.keys = torch.zeros(capacity, 32, device=model.embedding.weight.device)
        self.values = torch.zeros_like(self.keys)
        self.length = 0
        self.high_water = 0
        self.calls = 0
        self.rewinds = 0

    @property
    def kv_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.keys, self.values))

    def embed(self, ids):
        return self.model.embedding(ids)

    def start(self, prompt):
        self.rewind(0)
        return self.advance(prompt)

    def advance(self, ids):
        end = self.length + ids.numel()
        if end > len(self.keys):
            raise ValueError('capacity exceeded')
        e = self.embed(ids)
        prior = self.values[:self.length, -1].sum()
        self.keys[self.length:end] = e
        self.values[self.length:end] = e
        h = self.model.hidden(e, prior)
        self.length = end
        self.high_water = max(end, self.high_water)
        self.calls += 1
        return h, self.model.lm_head(h)

    def rewind(self, length):
        if not 0 <= length <= self.length:
            raise ValueError('invalid rewind')
        self.rewinds += int(length < self.length)
        self.keys[length:self.length].zero_()
        self.values[length:self.length].zero_()
        self.length = length


def snapshot(model):
    # Compare raw storage bytes, including signed zeros, not merely allclose.
    return {k: bytes(v.detach().cpu().contiguous().view(torch.uint8).flatten().tolist())
            for k, v in model.state_dict().items()}


def bpb(model, ids):
    with torch.no_grad():
        logits = model(ids)[1][:, :-1]
        return nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()).item() / math.log(2)


def train_draft(base, seed):
    """Train only draft weights on frozen-target trajectories, not eval prompts."""
    device = base.embedding.weight.device
    torch.manual_seed(seed + 100)
    g = torch.Generator(device=device).manual_seed(seed + 1000)
    draft = ConditionalDraft(32, 48).to(device)
    # Training prompts have length 6; held-out benchmark uses length 8/11.
    prompts = torch.randint(0, 256, (1024, 6), generator=g, device=device)
    with torch.no_grad():
        h = base(prompts)[0][:, -1]
        seq, future = prompts, []
        for _ in range(4):
            nxt = base(seq)[1][:, -1].argmax(-1)
            future.append(nxt)
            seq = torch.cat((seq, nxt[:, None]), dim=1)
        preceding = base.embedding(torch.stack(future[:3], dim=1))
        labels = torch.stack(future[1:], dim=1)
    opt = torch.optim.AdamW(draft.parameters(), lr=.008)
    for _ in range(120):
        ix = torch.randint(len(h), (64,), generator=g, device=device)
        loss = nn.functional.cross_entropy(draft(h[ix], preceding[ix]).reshape(-1, 256), labels[ix].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return draft.eval()


def test_detach_budget_and_bpb():
    base = TinyTarget(4)
    draft = ConditionalDraft(32, 48)
    h, _ = base(torch.tensor([[0, 255, 100, 42]]))
    emb = base.embedding(torch.tensor([[1, 2, 3]]))
    original = snapshot(base)
    anchor = torch.arange(128).reshape(4, 32)
    before = bpb(base, anchor)
    # Existing gradients must remain unchanged, not just zero after clearing.
    base.embedding.weight.grad = torch.ones_like(base.embedding.weight)
    draft(h[:, -1], emb).square().mean().backward()
    assert torch.equal(base.embedding.weight.grad, torch.ones_like(base.embedding.weight))
    assert base.lm_head.weight.grad is None
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in draft.parameters())
    trained = train_draft(base, 4)
    assert snapshot(base) == original
    assert bpb(base, anchor) == before
    assert torch.equal(base.embedding.weight.grad, torch.ones_like(base.embedding.weight))
    assert base.lm_head.weight.grad is None
    assert sum(p.numel() for p in trained.parameters()) == 48 * (32 + 768)
    assert sum(p.numel() for p in ConditionalDraft(1024).parameters()) <= 1_220_000
    with pytest.raises(ValueError):
        ConditionalDraft(4096, 4096)


def test_int8_roundtrip():
    torch.manual_seed(9)
    d = ConditionalDraft(32, 48)
    with torch.no_grad():
        d.down.weight[0].zero_()
    packed = d.pack_int8()
    buf = io.BytesIO()
    torch.save(packed, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=True)
    restored = ConditionalDraft(32, 48)
    restored.load_int8(loaded)
    repacked = restored.pack_int8()
    for name, (q, s) in packed.items():
        assert torch.equal(q, loaded[name][0]) and torch.equal(s, loaded[name][1])
        assert torch.equal(q, repacked[name][0]) and torch.equal(s, repacked[name][1])
    second = ConditionalDraft(32, 48)
    second.load_int8(repacked)
    assert snapshot(second) == snapshot(restored)
    h, e = torch.randn(5, 32), torch.randn(5, 3, 32)
    assert torch.equal(second(h, e), restored(h, e))


def test_prefix_causality_100_probes():
    torch.manual_seed(13)
    d, base = ConditionalDraft(32, 48), TinyTarget(1)
    for _ in range(100):
        ids = torch.randint(256, (1, 12))
        cut = int(torch.randint(1, 12, ()))
        changed = ids.clone()
        changed[:, cut:] = torch.randint(256, (1, 12-cut))
        h, l = base(ids)
        h2, l2 = base(changed)
        assert torch.equal(h[:, :cut], h2[:, :cut])
        assert torch.equal(l[:, :cut], l2[:, :cut])
        assert torch.equal(l[:, :cut], base(ids[:, :cut])[1])
        e = torch.randn(1, 3, 32)
        for k in (1, 2):
            altered = e.clone()
            altered[:, k:] = torch.randn_like(altered[:, k:])
            assert torch.equal(d(h[:, 0], e)[:, :k], d(h[:, 0], altered)[:, :k])


def assert_same_cache(a, b):
    assert a.length == b.length
    assert a.kv_bytes == b.kv_bytes
    assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)


def test_greedy_64_sequences_and_rewind():
    torch.manual_seed(32)
    base, draft = TinyTarget(2), ConditionalDraft(32, 48)
    rewinds = 0
    for i in range(64):
        prompt = torch.randint(0, 256, (1 + i % 12,))
        count = i % 24
        a, b = Session(base, len(prompt)+count), Session(base, len(prompt)+count)
        expected, s0 = decode(a, prompt, count)
        actual, s1 = decode(b, prompt, count, draft)
        assert torch.equal(expected, actual)
        assert bytes(expected.tolist()) == bytes(actual.tolist())
        assert_same_cache(a, b)
        assert a.calls == s0.passes + 1 and b.calls == s1.passes + 1
        assert s1.emitted == count and s1.passes + s1.accepted == count
        assert b.high_water <= len(prompt) + count
        rewinds += b.rewinds
    assert rewinds > 0  # random untrained heads exercise rejection and rewind


def test_rewind_on_exception():
    class Failing(Session):
        def advance(self, ids):
            result = super().advance(ids)
            if ids.numel() == 4:
                raise RuntimeError('injected after write')
            return result
    base = TinyTarget(2)
    target = Failing(base, 10)
    prompt = torch.tensor([1, 2])
    with pytest.raises(RuntimeError, match='injected'):
        decode(target, prompt, 4, ConditionalDraft(32))
    reference = Session(base, 10)
    with torch.no_grad():
        reference.start(prompt)
    assert_same_cache(target, reference)


def test_rejection_law_and_empirical():
    p = torch.zeros(256, dtype=torch.float64)
    q = p.clone()
    p[:3] = torch.tensor([.2, .3, .5], dtype=p.dtype)
    q[:3] = torch.tensor([.8, .2, 0.], dtype=q.dtype)
    accepted_mass = torch.minimum(p, q)
    residual = (p-q).clamp_min(0)
    assert torch.allclose(accepted_mass + residual, p, atol=1e-15, rtol=0)
    g = torch.Generator().manual_seed(125)
    counts = torch.zeros_like(p)
    rejected = 0
    for _ in range(6000):
        byte = torch.multinomial(q, 1, generator=g)[0]
        ok, emitted = reject_or_accept(p, q, byte, g)
        counts[emitted] += 1
        rejected += not ok
    assert rejected > 0
    assert (counts/6000-p).abs().max() < .035
    assert counts[3:].sum() == 0
    with pytest.raises(ValueError):
        reject_or_accept(p, q, torch.tensor(2), g)


def test_stochastic_chain_and_cache():
    # Compare joint distribution on a deliberately diffuse binary target.
    class Binary(TinyTarget):
        def __init__(self):
            super().__init__(1)
            with torch.no_grad():
                self.lm_head.weight.zero_()
                # Mask all but 0,1 with large negative prefix-independent scores.
                self.lm_head.weight[2:, :16] = -100
                self.lm_head.weight[0, 0] = .25
                self.lm_head.weight[1, 1] = .25
    base, draft = Binary(), ConditionalDraft(32, 16)
    # Strongly biased proposal, exercising residual corrections.
    torch.manual_seed(7)
    prompt = torch.tensor([0])
    g = torch.Generator().manual_seed(2026)
    counts = torch.zeros(2, 2, dtype=torch.float64)
    for _ in range(800):
        a = Session(base, 3)
        out, _ = decode(a, prompt, 2, draft, temperature=1., generator=g)
        assert out.max() <= 1
        counts[out[0], out[1]] += 1
        b = Session(base, 3)
        with torch.no_grad():
            b.start(torch.cat((prompt, out)))
        assert_same_cache(a, b)
    with torch.no_grad():
        first = distribution(base(prompt)[1][-1], 1.)[:2]
        exact = torch.stack([first[i]*distribution(base(torch.tensor([0,i]))[1][-1], 1.)[:2]
                             for i in range(2)])
    assert (counts/800-exact).abs().max() < .065


def test_five_seed_trained_cpu_benchmark():
    results = []
    for seed in range(5):
        base = TinyTarget(seed)
        original = snapshot(base)
        draft = train_draft(base, seed)
        g = torch.Generator().manual_seed(seed + 2000)
        prompts = [torch.randint(0, 256, (8+i%4,), generator=g) for i in range(12)]
        count = 64
        # Compare fixed-length identical outputs; warm both paths.
        def run(head):
            outputs, totals = [], [0, 0, 0, 0]
            for prompt in prompts:
                target = Session(base, len(prompt)+count)
                out, s = decode(target, prompt, count, head)
                outputs.append(out)
                for i, value in enumerate((s.accepted, s.proposed, s.passes, s.tested)):
                    totals[i] += value
            return outputs, totals
        run(None); run(draft)
        timings = [[], []]
        for rep in range(3):
            for arm in (0, 1) if rep % 2 == 0 else (1, 0):
                t = time.perf_counter()
                out, totals = run(draft if arm else None)
                timings[arm].append(time.perf_counter()-t)
                if arm:
                    actual, a = out, totals
                else:
                    expected = out
            assert all(torch.equal(x, y) for x,y in zip(actual,expected))
        assert snapshot(base) == original
        assert a[0] > 0 and a[2] < len(prompts)*count  # trained path must actually accept
        t0, t1 = (sorted(ts)[1] for ts in timings)
        results.append(dict(seed=seed, acceptance=a[0]/a[1], tested_acceptance=a[0]/a[3],
                            bytes_per_pass=len(prompts)*count/a[2], accepted=a[0], proposed=a[1],
                            passes=a[2], standard_passes=len(prompts)*count,
                            standard_seconds=t0, draft_seconds=t1, speedup=t0/t1))
    print('\nPHASE139_CPU ' + json.dumps(results, sort_keys=True))


@pytest.mark.parametrize('reject_at', [1, 2, 3, None])
def test_every_rejection_position_and_independent_flag_off(reject_at):
    base = TinyTarget(6)
    prompt = torch.tensor([255, 0, 128, 12])
    reference = Session(base, len(prompt)+4)
    expected = []
    with torch.no_grad():
        _, logits = reference.start(prompt)
        for _ in range(4):
            byte = logits[-1].argmax()
            expected.append(byte)
            _, logits = reference.advance(byte.reshape(1))
    expected = torch.stack(expected)
    off = Session(base, len(prompt)+4)
    out, stats = decode(off, prompt, 4)
    assert torch.equal(out, expected) and stats.passes == 4
    assert_same_cache(off, reference)

    class FaultInjection:
        """Oracle used ONLY to force each verifier branch, never benchmarked."""
        calls = 0
        def predict(self, state, step):
            self.calls += 1
            byte = expected[step+1]
            if self.calls == reject_at:
                byte = (byte+1) % 256
            logits = state.new_zeros(256)
            logits[byte] = 1
            return logits

    on = Session(base, len(prompt)+4)
    actual, stats = decode(on, prompt, 4, FaultInjection())
    assert torch.equal(actual, expected)
    assert_same_cache(on, reference)
    if reject_at is None:
        assert stats.passes == 1 and stats.accepted == 3 and on.rewinds == 0
    else:
        assert stats.passes >= 2 and on.rewinds >= 1
