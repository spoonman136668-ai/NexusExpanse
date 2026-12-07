"""Standalone CPU mechanics and learned-count synthetic diagnostic."""
import io
import math
import time
import statistics
import pytest
import torch
from context_aware_decoding import CADSession, contrastive_logits, generate, raw_entropy


class CausalFixture(torch.nn.Module):
    """Position-sensitive deterministic raw-byte model, immutable prefix cache."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(256, dtype=torch.float32), requires_grad=False)
        self.calls = []
        self.eval()

    def _score(self, prefix):
        k = sum((i + 1) * b for i, b in enumerate(prefix)) % 256
        return -((self.weight - k).abs()) / 12

    def prefill(self, data):
        assert torch.is_inference_mode_enabled()
        self.calls.append(('prefill', data))
        return self._score(data), data

    def advance(self, data, cache):
        assert torch.is_inference_mode_enabled()
        self.calls.append(('advance', data))
        return self._score(cache + data), cache + data


def test_flag_off_identity_and_no_prior():
    model = CausalFixture()
    s = CADSession(model, b'doc:', b'query', alpha=0)
    for b in b'next\x00\xff':
        assert s.scores() is s.ctx
        assert torch.equal(s.scores(), model._score(s.ctx_cache))
        s.append(b)
    assert s.prior_calls == 0 and not s.pending
    assert model.calls[0] == ('prefill', b'doc:query')
    # Independent baseline loop, not another invocation of CAD.
    prefix = b'doc:query'
    expected = bytearray()
    for _ in range(8):
        b = int(model._score(prefix).argmax())
        expected.append(b)
        prefix += bytes([b])
    assert generate(model, b'doc:', b'query', 8, alpha=0) == bytes(expected)
    x = torch.randn(256, dtype=torch.bfloat16)
    assert contrastive_logits(x, None, 0) is x


def test_no_parameters_mutation_or_donor_and_int8_fixture():
    model = CausalFixture()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    n = sum(p.numel() for p in model.parameters())
    # INT8 fixture checks byte custody, not Nexus quantizer compatibility.
    packed = model.weight.detach().round().clamp(-128, 127).to(torch.int8)
    saved = io.BytesIO(); torch.save(packed, saved)
    s = CADSession(model, b'doc:', b'q')
    for _ in range(8):
        s.append(int(s.scores().argmax()))
    assert sum(p.numel() for p in model.parameters()) == n
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert all(p.grad is None for p in model.parameters())
    assert s.donor_forward_calls == 0 and s.model is model
    saved.seek(0)
    assert torch.equal(torch.load(saved, weights_only=True), packed)
    assert torch.equal(model.weight.detach().round().clamp(-128, 127).to(torch.int8), packed)


@pytest.mark.parametrize('seed', range(5))
def test_prefix_and_full_recompute(seed):
    g = torch.Generator().manual_seed(seed)
    model = CausalFixture()
    for _ in range(20):
        context, query, a, b = [bytes(torch.randint(0, 256, (4,), generator=g).tolist()) for _ in range(4)]
        s = CADSession(model, context, query)
        t = CADSession(model, context, query)
        for x in a:
            assert torch.equal(s.scores(), t.scores())
            ref = contrastive_logits(model._score(s.ctx_cache), model._score(s.prior_cache), .5)
            assert torch.equal(s.scores(), ref)
            s.append(x); t.append(x)
        saved = s.scores().clone()
        for x in b:
            t.append(x); t.scores()
        assert torch.equal(saved, s.scores())
        assert s.ctx_cache == context + query + a
        assert s.prior_cache == query + a


def test_lazy_gate_and_boundary_catchup():
    model = CausalFixture()
    s = CADSession(model, b'ctx', b'q', entropy_threshold=1., entropy_fn=lambda _: 0., boundary_bytes=b'!')
    assert s.scores() is s.ctx and s.prior_calls == 0
    for x in b'ab!':
        s.append(x)
    assert torch.equal(s.scores(), contrastive_logits(model._score(b'ctxqab!'), model._score(b'qab!')))
    assert s.prior_cache == b'qab!' and s.prior_calls == 1
    for x in b'xy':
        s.append(x); assert s.scores() is s.ctx
    s.append(ord('!')); s.scores()
    assert s.prior_cache == b'qab!xy!' and s.prior_calls == 2
    assert model.calls[-1] == ('advance', b'xy!')
    empty = CADSession(model, b'', b'q'); assert empty.scores() is empty.ctx and empty.prior_calls == 0


def test_plausibility_mask_and_extremes():
    c = torch.full((256,), -1000., dtype=torch.float32)
    p = torch.zeros_like(c); c[10] = 1.; c[20] = 0.; p[99] = -3e38
    p[20] = -10.
    result = contrastive_logits(c, p, .5, .1)
    assert result.argmax() == 20 and result[99] == -torch.inf
    assert not torch.isnan(result).any() and torch.isfinite(result[10])
    assert contrastive_logits(c, p, .5, None).argmax() == 99
    p[99] = torch.nan
    with pytest.raises(ValueError, match='nonfinite'):
        contrastive_logits(c, p)
    assert math.isfinite(raw_entropy(c))
    assert raw_entropy(torch.zeros(256)) == pytest.approx(math.log(256))
    for alpha in (-1., float('nan'), float('inf')):
        with pytest.raises(ValueError): contrastive_logits(c, p, alpha)
    with pytest.raises(ValueError): contrastive_logits(c, p, .5, 0.)
    with pytest.raises(ValueError): contrastive_logits(c, torch.zeros(255))
    # Extreme discarded candidates must not overflow even at larger alpha.
    p[99] = -3e38
    assert contrastive_logits(c, p, 10., .1)[99] == -torch.inf
    with pytest.raises(ValueError, match='overflow'):
        contrastive_logits(c, p, 10., None)


class LearnedCounts(torch.nn.Module):
    """Fit smoothed conditional probabilities from noisy training examples.

    Context format is a single raw answer byte + ':'; query is one key byte.
    This intentionally narrow learned lookup is not a neural retrieval model.
    """
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        pairs = torch.rand(64, 94, generator=g).argsort(dim=1)[:, :2] + 33
        stale = torch.rand(64, 512, generator=g) < .72
        reliable = torch.rand(64, 512, generator=g) < .72
        answer = torch.where(stale, pairs[:, :1], pairs[:, 1:])
        shown = torch.where(reliable, stale, ~stale)
        prior = torch.ones(64, 256)
        prior.scatter_add_(1, answer, torch.ones_like(answer, dtype=torch.float32))
        contextual = torch.ones(64, 2, 256)
        for i in range(2):
            contextual[:, i].scatter_add_(1, answer, (shown == (i == 0)).float())
        self.register_buffer('prior', prior.log())
        self.register_buffer('contextual', contextual.log())
        self.register_buffer('pairs', pairs)
        self.eval()

    def prefill(self, data):
        key = data[-1]
        if len(data) == 1:
            return self.prior[key], data
        assert len(data) == 3 and data[1] == 58
        idx = 0 if data[0] == int(self.pairs[key, 0]) else 1
        return self.contextual[key, idx], data

    def advance(self, data, cache):
        raise AssertionError('one-byte evaluation only')


def run_seed(seed):
    model = LearnedCounts(seed)
    examples = [(bytes([int(model.pairs[k, i]), 58]), bytes([k]), int(model.pairs[k, i]), i)
                for k in range(64) for i in (0, 1)]
    def sweep(alpha):
        hits = [0, 0]; wrong_context_hits = 0
        for ctx, q, target, i in examples:
            predicted = generate(model, ctx, q, 1, alpha=alpha)[0]
            hits[i] += predicted == target
            if i == 0:
                wrong_context_hits += predicted == int(model.pairs[q[0], 1])
        return hits[1] / 64, hits[0] / 64, wrong_context_hits / 64
    scores = [sweep(0.), sweep(.5)]
    timings = [[], []]
    for order in ((0, 1), (1, 0), (0, 1)):
        for arm in order:
            start = time.perf_counter(); sweep((0., .5)[arm]); timings[arm].append(time.perf_counter() - start)
    return scores, statistics.median(timings[1]) / statistics.median(timings[0])


def test_five_seed_diagnostic():
    results = [run_seed(s) for s in range(13301, 13306)]
    gains = [b[0] - a[0] for (a, b), _ in results]
    preservations = [b[1] - a[1] for (a, b), _ in results]
    latency = statistics.median(r for _, r in results)
    for seed, (scores, ratio) in zip(range(13301, 13306), results):
        print(f'seed={seed} RAG={scores[0]} CAD={scores[1]} latency={ratio:.4f}x')
    print(f'mean_gain={statistics.mean(gains):.6f} median_latency={latency:.4f}x')
    assert statistics.mean(gains) >= .10
    assert sum(g > 0 for g in gains) >= 4
    assert min(preservations) >= -.02
    assert latency <= 5.0
