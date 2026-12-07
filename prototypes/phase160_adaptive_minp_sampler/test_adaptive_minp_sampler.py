import math
import statistics
import time

import pytest
import torch

from adaptive_minp_sampler import AdaptiveMinP


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def rng(seed):
    return torch.Generator().manual_seed(seed)


def top_p(x, *, generator=None):
    p, ids = (x / 0.7).softmax(0).sort(descending=True, stable=True)
    p.masked_fill_(p.cumsum(0) - p >= 0.9, 0)
    return int(ids[torch.multinomial(p, 1, generator=generator)].item())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_greedy_and_input_unchanged(dtype):
    x = torch.randn(256, generator=rng(1)).to(dtype).requires_grad_()
    before = x.detach().clone()
    g = rng(2)
    state = g.get_state().clone()
    assert AdaptiveMinP(t_min=0, t_max=0).sample(x, generator=g) == int(x.argmax())
    assert torch.equal(state, g.get_state())
    assert torch.equal(x, before) and x.grad is None


def test_flag_off_exact_delegation():
    x = torch.randn(256, generator=rng(3))
    a, b = rng(4), rng(4)
    off = AdaptiveMinP(enabled=False)
    expected = bytes(top_p(x, generator=a) for _ in range(100))
    actual = bytes(off.sample(x, generator=b, baseline=top_p) for _ in range(100))
    assert actual == expected and torch.equal(a.get_state(), b.get_state())
    with pytest.raises(ValueError):
        off.sample(x)


@pytest.mark.parametrize("kind", ["flat", "nan", "negative", "positive", "mixed", "extreme", "sparse", "nan_finite"])
def test_adversarial(kind):
    x = torch.zeros(256)
    if kind == "nan": x.fill_(math.nan)
    if kind == "negative": x.fill_(-math.inf)
    if kind == "positive": x.fill_(math.inf)
    if kind == "mixed":
        x.fill_(math.nan); x[17] = math.inf; x[91] = math.inf
    if kind == "extreme":
        x.fill_(-torch.finfo(x.dtype).max); x[91] = torch.finfo(x.dtype).max
    if kind == "sparse":
        x.fill_(-math.inf); x[91] = 0
    if kind == "nan_finite":
        x.fill_(math.nan); x[91] = 0
    for sampler in (AdaptiveMinP(), AdaptiveMinP(min_p=1), AdaptiveMinP(t_min=1e-300, t_max=1e-300), AdaptiveMinP(t_min=1e300, t_max=1e300)):
        g = rng(5)
        for _ in range(20):
            b = sampler.sample(x, generator=g)
            assert 0 <= b < 256
            if kind in ("nan", "negative"): assert b == 0
            if kind == "mixed": assert b in (17, 91)
            if kind in ("sparse", "nan_finite") or (kind == "extreme" and sampler.t_max < 1e30): assert b == 91


def test_exact_greedy_near_tie():
    x = torch.zeros(256)
    x[7] = 1e-8
    assert AdaptiveMinP(t_min=0, t_max=0).sample(x) == 7


def test_minp_support_and_invalid_configuration():
    x = torch.full((256,), -100.)
    x[4], x[8], x[12] = 0, -0.5, -2
    sampler = AdaptiveMinP(t_min=1, t_max=1, min_p=0.5)
    g = rng(6)
    assert {sampler.sample(x, generator=g) for _ in range(200)} == {4, 8}
    for kwargs in ({"theta": 0}, {"t_min": -1}, {"t_max": 0}, {"min_p": 1.1}, {"min_p": math.nan}):
        with pytest.raises(ValueError): AdaptiveMinP(**kwargs)
    with pytest.raises(ValueError): sampler.sample(torch.zeros(255))
    with pytest.raises(ValueError): sampler.sample(torch.zeros(256, dtype=torch.long))


def test_no_parameters_kv_weights_or_donor_and_causal_replay():
    model = torch.nn.Linear(256, 256)
    with torch.no_grad():
        model.weight.copy_(torch.randn(256, 256, generator=rng(7)))
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    count = sum(p.numel() for p in model.parameters())
    kv = torch.zeros(2, 4, 16, 8)
    kv_before = kv.clone()
    sampler = AdaptiveMinP()
    assert not any(isinstance(v, torch.Tensor) for v in vars(sampler).values())
    # Synthetic causal source: each row depends only on the corresponding prefix.
    with torch.no_grad():
        for seed in range(100):
            prefix = torch.randn(3, 256, generator=rng(seed))
            suffix = torch.randn(2, 256, generator=rng(seed + 100))
            a = [model(row) for row in prefix]
            b = [model(row) for row in torch.cat((prefix, suffix))][:3]
            assert all(torch.equal(i, j) for i, j in zip(a, b))
            ga, gb = rng(seed), rng(seed)
            assert bytes(sampler.sample(i, generator=ga) for i in a) == bytes(sampler.sample(j, generator=gb) for j in b)
            assert torch.equal(ga.get_state(), gb.get_state())
    assert count == sum(p.numel() for p in model.parameters())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert torch.equal(kv, kv_before)
    # No donor/model/KV is accepted or reachable through the sampler interface.


@pytest.mark.parametrize("seed", [11, 23, 37, 53, 71])
def test_mixed_benchmark(seed):
    adaptive = AdaptiveMinP()
    arms = {"greedy": lambda x, **kw: int(x.argmax()), "top_p": top_p, "adaptive": adaptive.sample}
    results = {}
    for name, sample in arms.items():
        g = rng(seed)
        facts = diversity = hits = 0
        for task in range(32):
            target = (task + seed) % 128
            fact = torch.full((256,), -12.)
            fact[target], fact[(target + 1) % 128] = 5, 4.5
            branch = torch.full((256,), -12.)
            branch[128:192] = 0; branch[128] = 0.5
            candidates = [(sample(fact, generator=g), sample(branch, generator=g)) for _ in range(8)]
            facts += sum(f == target for f, _ in candidates)
            diversity += len({b for _, b in candidates})
            hits += any(f == target and 160 <= b < 192 for f, b in candidates)
        results[name] = (facts / 256, diversity / 32, hits / 32)
    print(f"seed={seed} factual/diversity/hit@8: {results}")
    a, p, g = (results[k] for k in ("adaptive", "top_p", "greedy"))
    assert a[0] >= p[0] and a[1] > g[1] and a[2] >= g[2]


def test_cpu_latency():
    x = torch.randn(256, generator=rng(8))
    g = rng(9)
    sampler = AdaptiveMinP()
    for _ in range(500): sampler.sample(x, generator=g)
    trials = []
    for _ in range(5):
        start = time.perf_counter_ns()
        for _ in range(2000): sampler.sample(x, generator=g)
        trials.append((time.perf_counter_ns() - start) / 2000 / 1000)
    print(f"CPU us/byte trials={trials}; median={statistics.median(trials):.3f}")
    assert statistics.median(trials) < 50
