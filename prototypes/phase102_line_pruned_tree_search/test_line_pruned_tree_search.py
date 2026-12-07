"""Standalone CPU tests; no production checkpoints or GPU runs."""
from dataclasses import dataclass
from itertools import product

import pytest
import torch
from line_pruned_tree_search import KVPrefix, flat_best_of_four, line_pruned_tree_search


@dataclass(frozen=True)
class State:
    prompt: bytes
    output: bytes
    cache: KVPrefix


class ToyBackend(torch.nn.Module):
    """Causal two-choice line generator with a shared persistent KV cache.

    At each odd byte position emit LF; at each even position sample a/b.
    The model has no knowledge of the solution. The synthetic critic does.
    """
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(2))
        self.prefills = self.advances = self.forks = 0
        self.donor_forward_calls = 0

    def prefill(self, prompt):
        self.prefills += 1
        cache = KVPrefix()
        if prompt:
            x = torch.tensor(list(prompt), dtype=torch.float32).reshape(1, 1, -1, 1)
            cache = cache.append(x, x + 1000)
        return State(prompt, b'', cache)

    def fork(self, state):
        self.forks += 1
        return State(state.prompt, state.output, state.cache.fork())

    def logits(self, state):
        logits = torch.full((256,), -torch.inf)
        if len(state.output) % 2:
            logits[10] = 0
        else:
            logits[97:99] = self.bias
        return logits

    def advance(self, state, byte_id):
        self.advances += 1
        x = torch.tensor([[[[float(byte_id)]]]])
        return State(state.prompt, state.output + bytes([byte_id]), state.cache.append(x, x + 1000))

    def hidden(self, state):
        return torch.tensor(list(state.output), dtype=torch.float32)


def trap_critic(target):
    # Oracle-like positive control ONLY: every correct prefix gets a useful
    # dense signal. Neither Nexus nor the learned Phase 97 critic is tested.
    def score(prefix, hidden, mean):
        assert hidden.tolist() == list(prefix)
        decisions = prefix[::2]
        matched = 0
        for actual, expected in zip(decisions, target):
            if actual != expected:
                break
            matched += 1
        return float(matched) - (10.0 if matched != len(decisions) else 0.0)
    return score


def test_exact_kv_fork_isolation():
    source = torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2)
    original = source.clone()
    root = KVPrefix((source, source + 10))
    source.zero_()  # external aliases cannot corrupt sealed prefix
    tail = torch.full((1, 2, 1, 2), 99.)
    left = root.fork().append(tail, tail + 10)
    right = root.fork().append(-tail, -tail + 10)
    tail.zero_()
    assert left.shares_prefix(root) and right.shares_prefix(root)
    assert not left.shares_prefix(right)
    left_k, left_v = left.materialize()
    right_k, right_v = right.materialize()
    assert torch.equal(left_k[..., :3, :], original)
    assert torch.equal(right_k[..., :3, :], original)
    assert torch.equal(left_v[..., :3, :], original + 10)
    assert torch.equal(right_v[..., :3, :], original + 10)
    assert torch.all(left_k[..., -1, :] == 99)
    assert torch.all(right_k[..., -1, :] == -99)
    left_k.zero_(); left_v.zero_()
    assert torch.equal(root.materialize()[0], original)
    assert torch.equal(right.materialize()[0], right_k)
    assert torch.all(left.materialize()[0][..., -1, :] == 99)
    assert root.length == 3 and left.length == right.length == 4


@pytest.mark.parametrize('cap', [0, 1, 2, 3, 7, 13, 31, 32])
@pytest.mark.parametrize('search', [line_pruned_tree_search, flat_best_of_four])
def test_budget_and_no_redundant_prefill(cap, search):
    model = ToyBackend().eval()
    result = search(model, b'prompt', max_new_bytes=8, budget=cap, seed=9)
    assert result.generated_bytes == model.advances <= cap
    assert result.prefill_calls == model.prefills == 1
    assert result.fork_calls == model.forks
    assert len(result.output) <= 8
    assert result.complete == (len(result.output) == 8)
    if search is flat_best_of_four or cap == 32:
        assert result.generated_bytes == cap


@pytest.mark.parametrize('search', [line_pruned_tree_search, flat_best_of_four])
def test_repeatability_zero_parameters_and_weights(search):
    model = ToyBackend().eval()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    param_ids = [id(p) for p in model.parameters()]
    rng = torch.random.get_rng_state().clone()
    kwargs = dict(max_new_bytes=8, scorer=trap_critic(b'abba'), seed=77)
    a = search(model, b'\xc3\xa9', **kwargs)
    b = search(model, b'\xc3\xa9', **kwargs)
    assert a == b
    assert [id(p) for p in model.parameters()] == param_ids
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    assert model.donor_forward_calls == 0
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_boundary_and_stride_and_detached_hidden():
    model = ToyBackend().eval()
    seen = []
    def scorer(prefix, hidden, mean):
        assert hidden is not None and not hidden.requires_grad
        assert hidden.tolist() == list(prefix)
        seen.append(prefix)
        hidden.zero_()
        return mean
    result = line_pruned_tree_search(model, b'p', max_new_bytes=8,
                                     stride=6, scorer=scorer, seed=5)
    assert result.complete and result.generated_bytes == 32
    assert all(len(x) % 2 == 0 and x.endswith(b'\n') for x in seen)
    assert result.critic_calls == len(seen) == 16
    seen.clear()
    result = line_pruned_tree_search(ToyBackend().eval(), b'p', max_new_bytes=8,
                                     stride=1, newline_boundary=False, scorer=scorer)
    assert set(map(len, seen)) == set(range(1, 9))
    assert result.generated_bytes == 32


def test_strict_prefix_causality_mock_backend():
    model = ToyBackend().eval()
    root = model.prefill(b'abc')
    prefix = model.advance(root, 97)
    original = model.logits(prefix).clone()
    l = model.advance(model.fork(prefix), 10)
    r = model.advance(model.fork(prefix), 98)
    assert l.output != r.output
    assert torch.equal(original, model.logits(prefix))  # exact equality incl -inf
    assert torch.equal(l.cache.materialize()[0][..., :4, :], prefix.cache.materialize()[0])
    assert torch.equal(r.cache.materialize()[0][..., :4, :], prefix.cache.materialize()[0])
    assert torch.equal(model.logits(root), model.logits(model.prefill(b'abc')))


@pytest.mark.parametrize('bad', [-1, 33, 1.5, True])
def test_reject_invalid_budget(bad):
    m = ToyBackend()
    with pytest.raises(ValueError):
        line_pruned_tree_search(m, b'x', max_new_bytes=8, budget=bad)
    assert m.prefills == 0


def test_reject_invalid_logits_and_critic():
    class Bad(ToyBackend):
        def logits(self, state):
            return torch.full((256,), -torch.inf)
    m = Bad()
    with pytest.raises(ValueError, match='logits'):
        line_pruned_tree_search(m, b'x', max_new_bytes=8)
    assert m.advances == 0
    with pytest.raises(ValueError, match='critic'):
        line_pruned_tree_search(ToyBackend(), b'x', max_new_bytes=8, scorer=lambda *_: float('nan'))


def test_fallback_is_mean_sampling_logprob():
    for fn in [line_pruned_tree_search, flat_best_of_four]:
        r = fn(ToyBackend(), b'p', max_new_bytes=8, seed=0)
        assert r.complete and r.critic_calls == 0
        assert r.score == pytest.approx(-0.5 * torch.log(torch.tensor(2.)).item(), abs=1e-7)


@pytest.mark.parametrize('seed', [11, 23, 37, 51, 79])
def test_multistep_trap_matched_budget(seed):
    flat_wins = tree_wins = 0
    # All 16 four-decision targets, identical tasks, seeds and completion length.
    for seq in product(b'ab', repeat=4):
        target = bytes(seq)
        kw = dict(max_new_bytes=8, budget=32, scorer=trap_critic(target), seed=seed)
        flat = flat_best_of_four(ToyBackend().eval(), b'trap', **kw)
        tree = line_pruned_tree_search(ToyBackend().eval(), b'trap', stride=2, **kw)
        assert flat.complete and tree.complete
        assert flat.generated_bytes == tree.generated_bytes == 32
        flat_wins += int(flat.output[::2] == target)
        tree_wins += int(tree.output[::2] == target)
    print(f'seed={seed} flat={flat_wins}/16 tree={tree_wins}/16 bytes_per_arm_per_task=32')
    assert tree_wins > flat_wins
    assert tree_wins - flat_wins >= 4  # predeclared synthetic +25 pp gate
