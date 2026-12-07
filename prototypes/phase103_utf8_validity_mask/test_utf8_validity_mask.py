import math
from functools import lru_cache
import statistics
import time

import pytest
import torch

from utf8_validity_mask import State, UTF8ValidityMask


@lru_cache(maxsize=1)
def scalar_oracle():
    # Independent complete-codepoint oracle. Incremental Python decoding may
    # buffer an already impossible partial surrogate until the next byte.
    prefixes = [b'', b'\xc2', b'\xe1', b'\xf1', b'\xe0', b'\xed', b'\xf0', b'\xf4']
    allowed = {p: set() for p in prefixes}
    for cp in range(0x110000):
        if 0xd800 <= cp <= 0xdfff:
            continue
        raw = chr(cp).encode('utf-8', 'strict')
        for i, byte in enumerate(raw):
            if raw[:i] in allowed:
                allowed[raw[:i]].add(byte)
    return allowed


@pytest.mark.parametrize('controls', [False, True])
def test_all_state_rows_against_independent_python_encoder(controls):
    for prefix, allowed in scalar_oracle().items():
        m = UTF8ValidityMask(disallow_control_bytes=controls)
        m.consume(prefix)
        mask = m.legal_mask()
        for b in range(256):
            expected = b in allowed and not (controls and not prefix and
                       (b < 32 or b == 127) and b not in (9, 10, 13))
            assert bool(mask[b]) == expected, (prefix, b)
        assert mask.any()


@pytest.mark.parametrize('raw', [b'\xc0\x80', b'\xc1\xbf', b'\xe0\x9f\xbf',
    b'\xf0\x8f\xbf\xbf', b'\xed\xa0\x80', b'\xed\xbf\xbf',
    b'\xf4\x90\x80\x80', b'\xf5\x80\x80\x80', b'\x80', b'\xff', b'\xfe', b'\xc2A'])
def test_invalid_sequences_rejected_atomically(raw):
    m = UTF8ValidityMask()
    with pytest.raises(ValueError):
        m.consume(raw)
    assert m.state == State.ACCEPT
    with pytest.raises(UnicodeDecodeError):
        raw.decode('utf-8', 'strict')


@pytest.mark.parametrize('text', ['Hello\tworld\r\n', 'def f(x):\n    return x + 1\n',
    '中文、日本語、한국어', '🙂👩\u200d💻🌍', '\u007f\u0080\u07ff\u0800\ud7ff\ue000\uffff\U00010000\U0010ffff',
    '\x00\x01\x1f'])
def test_valid_text_preserved(text):
    raw = text.encode('utf-8')
    m = UTF8ValidityMask()
    for i, b in enumerate(raw):
        assert m.legal_mask(len(raw)-i)[b]
        m.advance(b, len(raw)-i)
    m.finish()
    assert raw.decode('utf-8', 'strict') == text


def test_control_policy_and_budget_rows():
    m = UTF8ValidityMask(disallow_control_bytes=True)
    for b in range(128):
        assert bool(m.legal_mask(1)[b]) == (b in (9, 10, 13) or 32 <= b <= 126)
    for budget, maximum_lead in [(1, 0x7f), (2, 0xdf), (3, 0xef), (4, 0xf4)]:
        mask = m.legal_mask(budget)
        assert mask[maximum_lead] == (budget != 1)  # DEL excluded
        assert not mask[maximum_lead+1:].any()
        assert mask.any()
    m.advance(0xf0, 4)
    with pytest.raises(ValueError):
        m.legal_mask(2)
    with pytest.raises(ValueError):
        m.finish()
    with pytest.raises(ValueError):
        m.advance(0x90, 2)
    m.advance(0x90, 3)
    m.advance(0x80, 2)
    m.advance(0x80, 1)
    m.finish()
    with pytest.raises(ValueError):
        m.legal_mask(0)


@pytest.mark.parametrize('temp', [0.0, 0.7, 1.0, 1.2])
@pytest.mark.parametrize('controls', [False, True])
def test_640_random_logit_streams(temp, controls):
    # 80 independently sampled streams per combination, 640 total. Randomized
    # length and logits; every eighth step strongly favors an illegal raw byte.
    g = torch.Generator().manual_seed(10300 + int(temp*10)*2 + int(controls))
    m = UTF8ValidityMask(disallow_control_bytes=controls)
    for stream in range(80):
        m.reset()
        n = int(torch.randint(1, 81, (), generator=g))
        raw = bytearray()
        for i, row in enumerate(torch.randn(n, 256, generator=g) * 2):
            if i % 8 == 0:
                row[255] = 80
            logits = m.mask_logits(row, n-i)
            if temp == 0.0:
                b = int(logits.argmax())
            else:
                b = int(torch.multinomial(torch.softmax((logits.float() - logits.float().max()) / temp, -1), 1, generator=g))
            m.advance(b, n-i)
            raw.append(b)
        m.finish()
        assert len(raw) == n
        raw.decode('utf-8', 'strict')
        if controls:
            assert all(b in (9, 10, 13) or b >= 32 and b != 127 for b in raw)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_flag_off_bit_parity(dtype):
    m = UTF8ValidityMask(enabled=False)
    x = torch.randn(256).to(dtype)
    x[0], x[1], x[2], x[3] = float('nan'), float('inf'), -float('inf'), -0.0
    snapshot = x.view(torch.uint8).clone()
    assert m.mask_logits(x, 0) is x
    m.advance(255)
    assert m.can_stop()
    assert torch.equal(x.view(torch.uint8), snapshot)
    assert m.legal_mask().all()


@pytest.mark.parametrize('value', [-torch.inf, torch.nan, torch.inf])
@pytest.mark.parametrize('prefix', [b'', b'\xf4', b'\xed'])
def test_nonfinite_fail_safe(value, prefix):
    m = UTF8ValidityMask()
    m.consume(prefix)
    logits = torch.full((256,), value)
    out = m.mask_logits(logits)
    assert torch.equal(torch.isfinite(out), m.legal_mask())
    assert not torch.isnan(out).any()
    assert torch.isneginf(out[~m.legal_mask()]).all()
    assert torch.isfinite(torch.softmax(out-out.max(), -1)).all()


def test_exact_prefix_causality_and_independent_state():
    prefix = 'a中🙂b'.encode()
    g = torch.Generator().manual_seed(103)
    x = torch.randn(len(prefix), 256, generator=g)
    a, b = UTF8ValidityMask(), UTF8ValidityMask()
    for i, byte in enumerate(prefix):
        # Same known horizon; different unseen suffixes cannot enter mask API.
        b.reset()
        b.consume(prefix[:i])
        ma, mb = a.mask_logits(x[i], 100-i), b.mask_logits(x[i], 100-i)
        assert torch.equal(ma, mb)
        finite = torch.isfinite(ma)
        assert (ma[finite]-mb[finite]).abs().max().item() == 0.0
        a.advance(byte)
    b.legal_mask().fill_(False)
    assert b.legal_mask().any()


def test_valid_text_conditional_bpb_nonincrease_and_no_mutation():
    g = torch.Generator().manual_seed(104)
    raw = 'Hello, 世界!\n🙂'.encode()
    m = UTF8ValidityMask()
    base, masked = 0.0, 0.0
    for b in raw:
        x = torch.randn(256, generator=g, dtype=torch.float64)
        old = x.clone()
        y = m.mask_logits(x)
        base -= torch.log_softmax(x, -1)[b].item()/math.log(2)
        masked -= torch.log_softmax(y, -1)[b].item()/math.log(2)
        assert torch.equal(x, old)
        m.advance(b)
    assert masked/len(raw) <= base/len(raw)
    m.finish()


def test_fast_path_equivalence_and_latency():
    m = UTF8ValidityMask()
    x = torch.randn(256)
    assert torch.equal(m.mask_logits(x), m.mask_logits(x, repair_nonfinite=False))
    n = 4000
    for repair in (False, True):
        for _ in range(100):
            m.mask_logits(x, 100, repair_nonfinite=repair)
        times = []
        for _ in range(5):
            t = time.perf_counter_ns()
            for _ in range(n):
                m.mask_logits(x, 100, repair_nonfinite=repair)
                m.advance(65, 100)
            times.append((time.perf_counter_ns()-t)/n/1e6)
        median = statistics.median(times)
        print(f'repair={repair}: {median:.6f} ms/byte (CPU mask + advance)')
        assert median < 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA hardware unavailable')
def test_cuda_equivalence():
    cpu, gpu = UTF8ValidityMask(), UTF8ValidityMask(device='cuda')
    x = torch.randn(256)
    for b in 'a🙂中'.encode():
        assert torch.equal(cpu.mask_logits(x, 20), gpu.mask_logits(x.cuda(), 20).cpu())
        cpu.advance(b, 20)
        gpu.advance(b, 20)
    gpu.finish()


def test_100_matched_prefix_probes():
    g = torch.Generator().manual_seed(103103)
    for _ in range(100):
        # Exercise accepting and incomplete states by cutting valid UTF-8 at
        # arbitrary byte positions, not just Unicode character boundaries.
        chars = ['a', '中', '🙂', '\u0080', '\ud7ff', '\U0010ffff', '\n']
        raw = ''.join(chars[int(i)] for i in torch.randint(len(chars), (12,), generator=g)).encode()
        cut = int(torch.randint(len(raw)+1, (), generator=g))
        prefix = raw[:cut]
        left, right = UTF8ValidityMask(), UTF8ValidityMask()
        left.consume(prefix)
        for byte in prefix:
            right.advance(byte)
        x = torch.randn(256, generator=g)
        a, b = left.mask_logits(x, 128-cut), right.mask_logits(x, 128-cut)
        assert torch.equal(a, b)
        assert (a[torch.isfinite(a)]-b[torch.isfinite(b)]).abs().max().item() == 0.0


def test_sampling_repaired_positive_infinity_at_low_temperature():
    m = UTF8ValidityMask()
    m.consume(b'\xed')
    x = torch.full((256,), torch.nan)
    x[0x80] = x[0x9f] = x[0xa0] = torch.inf
    y = m.mask_logits(x).float()
    probs = torch.softmax((y - y.max()) / 0.7, -1)
    assert probs[0x80] == probs[0x9f] == 0.5
    assert probs[0xa0] == 0
    assert probs.sum() == 1
