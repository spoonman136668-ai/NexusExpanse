"""Standalone invariants and bounded synthetic diagnostic (not model qualification)."""
import io
import json
import time

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from neural_register_bank import NeuralRegisterBank, pack_int8, unpack_int8


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def trained_bank():
    torch.manual_seed(108)
    bank = NeuralRegisterBank(32)
    with torch.no_grad():
        bank.out.weight.normal_(0, 0.1)
    return bank


def test_budget_zero_shock_and_flag_off():
    bank = NeuralRegisterBank()
    assert sum(p.numel() for p in bank.parameters()) == 159888
    assert 159888 / 122100000 <= 0.005
    h = torch.randn(2, 8, 768)
    h[0, 0, 0] = -0.0
    y, s = bank(h)
    assert (y - h).abs().max().item() == 0.0
    assert s.shape == (2, 8, 64)
    assert s.count_nonzero() > 0
    off, absent = bank(h, enabled=False)
    assert off is h and absent is None
    assert torch.equal(off.view(torch.uint8), h.view(torch.uint8))
    assert bank.step(h[:, 0], s, enabled=False)[1] is s


def test_delta_rule_and_read_before_write():
    bank = trained_bank()
    h = torch.randn(2, 32)
    s = torch.randn(2, 8, 64)
    before = s.clone()
    y, actual = bank.step(h, s)
    a = (bank.address(h).softmax(-1) * bank.gate(h).sigmoid())[..., None]
    expected = (1 - a) * s + a * bank.value(h)[:, None, :]
    scores = (s * bank.query(h)[:, None]).sum(-1) / 8
    assert torch.equal(actual, expected)
    assert torch.equal(y, h + bank.out((scores.softmax(-1)[..., None] * s).sum(1)))
    assert torch.equal(s, before)
    assert torch.equal(bank.step(h)[0], h)


@torch.no_grad()
def test_prefix_stream_chunks_and_boundaries():
    bank = trained_bank().eval()
    h = torch.randn(3, 31, 32)
    mask = torch.rand(3, 31) > 0.3
    y, end = bank(h, active=mask)
    for i in range(1, h.shape[1] + 1):
        p, _ = bank(h[:, :i], active=mask[:, :i])
        assert torch.equal(p, y[:, :i])
    changed = h.clone()
    changed[:, 15:] = torch.randn_like(changed[:, 15:]) * 100
    assert torch.equal(bank(changed, active=mask)[0][:, :15], y[:, :15])
    s, pieces = None, []
    for t in range(h.shape[1]):
        p, s = bank.step(h[:, t], s, active=mask[:, t])
        pieces.append(p)
    assert (torch.stack(pieces, 1) - y).abs().max().item() <= 1e-5
    assert torch.equal(s, end)
    p, s = bank(h[:, :11], active=mask[:, :11])
    q, s = bank(h[:, 11:], s, active=mask[:, 11:])
    assert torch.equal(torch.cat((p, q), 1), y)
    assert torch.equal(s, end)
    assert torch.equal(y[~mask], h[~mask])
    frozen, same = bank.step(h[:, 0], end, active=torch.zeros(3, dtype=torch.bool))
    assert torch.equal(frozen, h[:, 0]) and torch.equal(same, end)


@torch.inference_mode()
def test_fixed_storage_and_stream_isolation():
    bank = trained_bank().eval()
    h = torch.randn(2, 32)
    s = None
    for _ in range(512):
        _, s = bank.step(h, s)
        assert s.untyped_storage().nbytes() == 2 * 512 * 4
        assert s.grad_fn is None
    a, b = bank.step(h, s)
    for i in range(2):
        x, z = bank.step(h[i:i+1], s[i:i+1])
        torch.testing.assert_close(x, a[i:i+1], atol=1e-5, rtol=0)
        torch.testing.assert_close(z, b[i:i+1], atol=1e-5, rtol=0)
    assert list(bank.buffers()) == []


def test_gradient_reaches_register_writer_after_unfreezing():
    bank = trained_bank()
    h = torch.randn(2, 8, 32, requires_grad=True)
    y, _ = bank(h)
    y[:, -1].square().mean().backward()
    for p in bank.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0
    assert h.grad[:, :-1].count_nonzero() > 0


def test_int8_save_reload_repack():
    bank = trained_bank().eval()
    packed = pack_int8(bank)
    f = io.BytesIO()
    torch.save(packed, f)
    f.seek(0)
    loaded = torch.load(f, weights_only=True)
    restored = unpack_int8(NeuralRegisterBank(32), loaded).eval()
    repacked = pack_int8(restored)
    for name in packed:
        for field in ("q", "scale"):
            assert torch.equal(packed[name][field], loaded[name][field])
            assert torch.equal(packed[name][field], repacked[name][field])
    other = unpack_int8(NeuralRegisterBank(32), packed).eval()
    h = torch.randn(2, 20, 32)
    with torch.no_grad():
        a, s = other(h)
        b, t = restored(h)
    assert torch.equal(a, b) and torch.equal(s, t)


class ToyAttention(nn.Module):
    def __init__(self, registers=False):
        super().__init__()
        self.embed = nn.Embedding(256, 32)
        self.qkv = nn.Linear(32, 96)
        self.head = nn.Linear(32, 14)
        self.bank = NeuralRegisterBank(32) if registers else None

    def forward(self, x):
        h = self.embed(x)
        q, k, v = self.qkv(h).chunk(3, -1)
        h = h + F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], is_causal=True).squeeze(1)
        if self.bank is not None:
            h, _ = self.bank(h)
        return self.head(h).split((4, 2, 8), -1)


def examples(seed, batch, length):
    g = torch.Generator().manual_seed(seed)
    op = torch.randint(0, 12, (batch, length), generator=g)
    x = torch.tensor(list(b"abcdt+......"))[op]
    state = torch.zeros(batch, dtype=torch.long)
    labels = []
    for t in range(length):
        state = torch.where(op[:, t] < 4, op[:, t], state)
        labels.append(state)
    return x, (torch.stack(labels, 1), (op == 4).long().cumsum(1) % 2, (op == 5).long().cumsum(1) % 8)


def diagnostic(seed, registers):
    torch.manual_seed(seed)
    model = ToyAttention(registers)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    start = time.perf_counter()
    for step in range(32):
        x, labels = examples(100000 + seed * 100 + step, 12, 24)
        loss = sum(F.cross_entropy(p.flatten(0, 1), y.flatten()) for p, y in zip(model(x), labels))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        x, labels = examples(900000 + seed, 48, 48)
        scores = [(p.argmax(-1) == y).float().mean().item() for p, y in zip(model(x), labels)]
    return {"accuracy": scores, "parameters": sum(p.numel() for p in model.parameters()), "seconds": round(time.perf_counter() - start, 3)}


@pytest.mark.parametrize("seed", [108, 109, 110, 111, 112])
def test_synthetic_diagnostic(seed):
    plain, bank = diagnostic(seed, False), diagnostic(seed, True)
    print(json.dumps({"seed": seed, "plain": plain, "registers": bank}))
    assert all(0 <= x <= 1 for r in (plain, bank) for x in r["accuracy"])
