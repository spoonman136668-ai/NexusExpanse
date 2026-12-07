import random

import pytest
import torch
from torch import nn

from panic_kv_backtracking import decode


class TrapKV(nn.Module):
    """Synthetic causal state with real K/V tensors; not NexusExpanse."""
    def __init__(self, target, wrong, prompt=b"prompt ", *, bad_alt=False):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(256), requires_grad=False)
        self.target, self.wrong, self.bad_alt = target, wrong, bad_alt
        self.prompt_length = len(prompt)
        self.keys = torch.tensor(list(prompt), dtype=torch.int64)
        self.values = self.keys.square() + 3
        self.rewinds = 0
        self.trace = []
        self.donor_forward_calls = 0

    @property
    def length(self):
        return self.keys.numel()

    def append(self, byte):
        self.keys = torch.cat((self.keys, torch.tensor([byte])))
        self.values = torch.cat((self.values, torch.tensor([byte * byte + 3])))

    def rewind(self, length):
        assert self.prompt_length <= length <= self.length
        self.keys = self.keys[:length].clone()
        self.values = self.values[:length].clone()
        self.rewinds += 1

    def next_logits(self):
        prefix = bytes(self.keys[self.prompt_length:].tolist())
        logits = self.weight.clone()
        if not prefix:
            logits.fill_(-12)
            logits[self.wrong], logits[self.target[0]] = 5., 4.8
        elif self.target.startswith(prefix) and not self.bad_alt:
            logits.fill_(-12)
            logits[self.target[len(prefix) % len(self.target)]] = 5.
        self.trace.append((prefix, logits.clone()))
        return logits


def fixture(seed, **kwargs):
    chars = random.Random(seed).sample(list(range(65, 91)), 7)
    return TrapKV(bytes(chars[:6]), chars[6], **kwargs)


def greedy(kv, n):
    out = bytearray()
    with torch.inference_mode():
        for _ in range(n):
            byte = int(kv.next_logits().argmax())
            kv.append(byte)
            out.append(byte)
    return bytes(out)


def test_flag_off_and_weights():
    a, b = fixture(0), fixture(0)
    before = {k: v.detach().clone() for k, v in a.state_dict().items()}
    nparams = sum(p.numel() for p in a.parameters())
    off = decode(a, 6, violates=lambda _: pytest.fail("flag-off grammar called"))
    assert off.completion == greedy(b, 6)
    assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
    assert off.bytes_spent == 6 and a.rewinds == 0
    c = fixture(0)
    decode(c, 6, max_backtracks=2)
    assert sum(p.numel() for p in c.parameters()) == nparams
    assert all(torch.equal(v, c.state_dict()[k]) for k, v in before.items())
    assert all(p.grad is None for p in c.parameters())
    assert c.donor_forward_calls == 0


def test_exact_rewind_and_accepted_cache():
    a, b = fixture(3), fixture(3)
    k, v, logits = a.keys.clone(), a.values.clone(), a.next_logits().clone()
    a.append(a.wrong)
    a.append(0)
    a.rewind(len(k))
    assert torch.equal(k, a.keys) and torch.equal(v, a.values)
    assert torch.equal(logits, a.next_logits())
    result = decode(a, 6, max_backtracks=2)
    for byte in result.completion:
        b.append(byte)
    assert result.completion == a.target and result.backtracks == 1
    assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
    assert torch.equal(a.next_logits(), b.next_logits())


def test_rejected_branch_replays_exactly():
    a, b = fixture(5, bad_alt=True), fixture(5, bad_alt=True)
    result = decode(a, 6, max_backtracks=2)
    assert result.completion == greedy(b, 6)
    assert result.accepted_alternatives == 0 and result.backtracks == 1
    assert a.rewinds == 2 and result.extra_bytes == 6
    assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)


@pytest.mark.parametrize("cap", [0, 1, 2])
def test_cap_and_grammar(cap):
    a = fixture(8)
    # Every byte is a boundary; every prefix fails grammar. Retrying must stop.
    import panic_kv_backtracking as module
    old = module.BOUNDARIES
    try:
        module.BOUNDARIES = frozenset(range(256))
        result = decode(a, 10, max_backtracks=cap, violates=lambda _: True)
    finally:
        module.BOUNDARIES = old
    assert result.backtracks == cap
    assert len(result.completion) == 10
    assert result.bytes_spent <= 10 * (1 + 2 * cap)
    assert a.rewinds <= 2 * cap


@pytest.mark.parametrize("cap", [-1, 3, 1.5, True])
def test_invalid_cap(cap):
    with pytest.raises(ValueError):
        decode(fixture(0), 5, max_backtracks=cap)


def test_zero_horizon_and_no_second():
    a = fixture(0)
    assert decode(a, 0, max_backtracks=2).bytes_spent == 0
    a.next_logits = lambda: torch.tensor([0.] + [-torch.inf] * 255)
    result = decode(a, 5, max_backtracks=2, violates=lambda _: True)
    assert result.backtracks == 0 and result.completion == bytes(5)


def test_prefix_causality_100_probes():
    for seed in range(100):
        a, b = fixture(seed), fixture(seed)
        n = 1 + seed % 6
        decode(a, n, max_backtracks=2)
        decode(b, 9, max_backtracks=2)
        # Compare every model call, including speculative ones, until the
        # shorter run ends. Output horizon itself is not a model input.
        assert len(a.trace) <= len(b.trace)
        for (p, x), (q, y) in zip(a.trace, b.trace):
            assert p == q and torch.equal(x, y)


@pytest.mark.parametrize("seed", range(5))
def test_garden_path(seed):
    greedy_hits = panic_hits = extra = 0
    for case in range(12):
        a, b = fixture(100 * seed + case), fixture(100 * seed + case)
        greedy_hits += greedy(a, 6) == a.target
        result = decode(b, 6, max_backtracks=2)
        panic_hits += result.completion == b.target
        extra += result.extra_bytes
        assert result.backtracks <= 2 and result.bytes_spent <= 30
    print(f"seed={seed} greedy={greedy_hits}/12 panic={panic_hits}/12 extra_bytes={extra}")
    assert greedy_hits == 0 and panic_hits == 12 and extra == 36


def test_grammar_can_trigger_before_entropy():
    a = fixture(14)
    result = decode(a, 6, max_backtracks=1, tau_panic=6.0,
                    violates=lambda prefix: prefix[0] == a.wrong)
    assert result.completion == a.target
    assert result.backtracks == 1 and result.extra_bytes == 1


def test_latest_boundary_not_prompt_rewind():
    a = fixture(19)
    original_logits = a.next_logits
    original_rewind = a.rewind
    stops = []

    def logits():
        if a.length == a.prompt_length:
            x = torch.full((256,), -12.)
            x[32] = 5.
            return x
        a.prompt_length += 1
        try:
            return original_logits()
        finally:
            a.prompt_length -= 1

    def rewind(length):
        stops.append(length)
        original_rewind(length)

    a.next_logits, a.rewind = logits, rewind
    result = decode(a, 7, max_backtracks=2)
    assert result.completion == b" " + a.target
    assert stops == [a.prompt_length + 1]
