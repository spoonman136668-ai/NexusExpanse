import math
import random

import pytest
import torch
from torch import nn

from active_inference_controller import Action, ActiveInferenceController, posterior, score

# Fixed local smoke protocol, not a production model or live tool benchmark.
SEEDS = (11, 23, 37, 41, 53)
POLICIES = ("random", "goal", "active")


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def binary(name, positive, n=8, reliability=0.98, cost=0.01):
    yes = torch.tensor([reliability if h in positive else 1-reliability for h in range(n)], dtype=torch.float64)
    return Action(name, (b"yes", b"no"), torch.stack((yes, 1-yes), 1), cost)


def menu():
    # Eight individual file inspections and three cross-file diagnostic tests.
    direct = [binary(f"inspect/file_{h}.py", {h}) for h in range(8)]
    grouped = [binary(f"test/subsystem_{bit}", {h for h in range(8) if h & (1 << bit)}, cost=0.02) for bit in range(3)]
    return direct + grouped


def test_bayes_and_normalization():
    a = Action("query", (b"yes", b"no"), torch.tensor([[0.8, 0.2], [0.2, 0.8]], dtype=torch.float64))
    q = posterior([0.25, 0.75], a, b"yes")
    torch.testing.assert_close(q, torch.tensor([4/7, 3/7], dtype=torch.float64), atol=1e-14, rtol=0)
    assert abs(float(q.sum()) - 1) < 1e-14
    assert torch.equal(posterior([1, 0], a, b"yes"), torch.tensor([1., 0.], dtype=torch.float64))


def test_information_gain_analytic_and_null():
    perfect = binary("perfect", {0}, n=2, reliability=1, cost=0)
    null = binary("null", {0}, n=2, reliability=0.5, cost=0)
    assert score([0.5, 0.5], perfect) == pytest.approx((-math.log(2), 0, math.log(2)))
    assert score([0.5, 0.5], null) == pytest.approx((0.5, 0.5, 0))
    for a in menu():
        for q in ([1]*8, [0, 0, 0, 1, 0, 0, 0, 0], list(range(8))):
            assert score(q, a)[2] >= 0


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("budget", [0, 1, 2, 9])
def test_budget_and_exhaustion(policy, budget):
    actions = [binary(str(i), {0}, n=2, reliability=0.5) for i in range(3)]
    calls = []
    def observe(name):
        calls.append(name)
        return b"yes"
    r = ActiveInferenceController(budget=budget).run([1, 1], actions, observe, policy)
    assert r.steps == len(calls) == min(budget, 3)
    assert len(set(calls)) == len(calls)
    assert r.reason == ("budget" if budget <= 3 else "exhausted")


def test_immediate_stop_and_impossible_observation():
    a = binary("perfect", {0}, n=2, reliability=1)
    c = ActiveInferenceController(budget=4)
    assert c.run([0.99, 0.01], [a], lambda _: pytest.fail("called after confidence")).steps == 0
    r = c.run([1, 1], [a], lambda _: b"yes")
    assert (r.steps, r.reason, r.hypothesis) == (1, "confidence", 0)
    with pytest.raises(ValueError):
        posterior([1, 0], a, b"no")
    with pytest.raises(ValueError):
        c.run([1, 1], [a], lambda _: b"unexpected")


def test_no_retry_on_tool_failure():
    calls = []
    def fail(name):
        calls.append(name)
        raise RuntimeError("tool failed")
    with pytest.raises(RuntimeError):
        ActiveInferenceController().run([1]*8, menu(), fail)
    assert len(calls) == 1


def test_validation():
    with pytest.raises(ValueError):
        ActiveInferenceController(budget=-1)
    with pytest.raises(ValueError):
        posterior([float("nan"), 1], binary("x", {0}, n=2), b"yes")
    with pytest.raises(ValueError):
        Action("bad", (b"yes", b"no"), [[0.4, 0.4]])
    a = binary("x", {0}, n=2)
    with pytest.raises(ValueError):
        ActiveInferenceController().run([1, 1], [a, a], lambda _: b"yes")


def test_zero_parameters_and_base_drift():
    base = nn.Linear(8, 256)
    x = torch.arange(8, dtype=torch.float32)
    before = {k: v.clone() for k, v in base.state_dict().items()}
    logits = base(x).detach().clone()
    c = ActiveInferenceController()
    assert sum(p.numel() for p in c.parameters()) == 0
    assert not c.state_dict()
    c.run([1]*8, menu(), lambda _: b"no")
    assert all(torch.equal(v, before[k]) for k, v in base.state_dict().items())
    assert torch.equal(logits, base(x))
    assert all(p.grad is None for p in base.parameters())


def benchmark(seed):
    rng = random.Random(seed)
    actions = menu()
    truths = list(range(8))*4
    rng.shuffle(truths)
    stats = {p: [] for p in POLICIES}
    controller = ActiveInferenceController(beta=1.0, tau_solve=0.90, budget=5)
    for case, truth in enumerate(truths):
        # Pre-draw potential observations once; every policy sees the same
        # outcome for a given action, but only through the selected callback.
        observations = {a.name: a.outcomes[0 if rng.random() < float(a.likelihood[truth, 0]) else 1] for a in actions}
        for policy in POLICIES:
            r = controller.run([1]*8, actions, observations.__getitem__, policy, seed*1000+case)
            solved = r.reason == "confidence" and r.hypothesis == truth
            wrong = r.reason == "confidence" and r.hypothesis != truth
            stats[policy].append((solved, wrong, r.steps))
    return {p: (sum(s for s, _, _ in rows), sum(w for _, w, _ in rows),
                sum(n for s, _, n in rows if s), sum(n for _, _, n in rows))
            for p, rows in stats.items()}


@pytest.mark.parametrize("seed", SEEDS)
def test_matched_benchmark(seed):
    r = benchmark(seed)
    print(f"seed={seed}: {r}")
    for solved, wrong, solved_steps, all_steps in r.values():
        assert 0 <= solved + wrong <= 32
        assert solved <= solved_steps <= 5*solved
        assert solved_steps <= all_steps <= 160
    # Benchmark outcomes are reported, not turned into an engineering pass.


def test_deterministic_trace():
    c = ActiveInferenceController()
    for policy in POLICIES:
        args = ([1]*8, menu(), lambda _: b"no", policy, 123)
        assert c.run(*args) == c.run(*args)
