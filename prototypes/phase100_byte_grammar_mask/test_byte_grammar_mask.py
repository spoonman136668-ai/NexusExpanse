import json
import time

import pytest
import torch

from byte_grammar_mask import ByteGrammarMask, GrammarError, mask_logits


def feed(g, data):
    for b in data:
        assert g.mask()[b].item(), (g.mode, data, b, g.phase)
        g.step(b)
    return g


def balanced(data):
    """Independent batch scanner for the declared lexical subset."""
    s = data.decode('utf-8', errors='strict')
    stack = []
    i = 0
    pairs = {'(': ')', '[': ']', '{': '}'}
    while i < len(s):
        c = s[i]
        if c in "'\"":
            q = c * (3 if s.startswith(c * 3, i) else 1)
            i += len(q)
            while i < len(s) and not s.startswith(q, i):
                i += 2 if s[i] == '\\' else 1
            if not s.startswith(q, i): return False
            i += len(q)
        else:
            if c in pairs: stack.append(pairs[c])
            elif c in ')]}':
                if not stack or stack.pop() != c: return False
            i += 1
    return not stack


@pytest.mark.parametrize('mode', ['json', 'code', 'answer', 'fence'])
def test_random_and_adversarial_streams(mode):
    gen = torch.Generator().manual_seed(100)
    for seed in range(128):
        g = ByteGrammarMask(mode, max_depth=8)
        output = bytearray()
        for i in range(48):
            scores = torch.randn(256, generator=gen)
            if seed % 4 == 1:  # try to force illegal raw continuation/closer
                scores[(128, 125, 255, 93)[i % 4]] = 1e6
            elif seed % 4 == 2:
                scores.fill_(float('nan'))
            elif seed % 4 == 3:
                scores.fill_(float('-inf'))
                scores[(34, 92, 123, 240)[i % 4]] = float('inf')
            legal = g.mask()
            assert legal.any()
            constrained = mask_logits(scores, g)
            assert torch.isfinite(constrained).any()
            assert torch.isneginf(constrained[~legal]).all()
            b = int(constrained.argmax())
            g.step(b); output.append(b)
        output.extend(g.finish())
        assert g.complete
        raw = bytes(output)
        raw.decode('utf-8', errors='strict')
        if mode == 'json': json.loads(raw)
        elif mode == 'code': assert balanced(raw), raw
        elif mode == 'answer': assert raw.startswith(b'<answer>') and raw.rstrip().endswith(b'</answer>')
        else: assert raw.startswith(b'```\n') and raw.rstrip().endswith(b'\n```')


@pytest.mark.parametrize('raw', [b'{}', b'[]', b'null', b'true', b'false', b'-0', b'0.1e-2',
    b'123E+04', b' [1, {"a": [true, null, -12.5]}] \r\n',
    b'"\\uD800"', b'"\\\\\\/\\b\\f\\n\\r\\t\\\""',
    '"é€😀中文"'.encode(), '{"\u00e9":"\U0001f600"}'.encode()])
def test_valid_json(raw):
    assert feed(ByteGrammarMask(), raw).complete
    json.loads(raw)


@pytest.mark.parametrize('raw', [b'01', b'-01', b'[1,]', b'{"a":1,}', b'{1:2}', b'[}',
    b'"\x00"', b'"\\q"', b'"\\u0g00"', b'NaN', b'Infinity', b'truex',
    b'"\xc0\x80"', b'"\xed\xa0\x80"', b'"\xf4\x90\x80\x80"', b'"\xe0\x80\x80"',
    b'"\xf5\x80\x80\x80"', b'"\x80"', b'"\xe2A"', b'\xef\xbb\xbf{}'])
def test_invalid_json(raw):
    g = ByteGrammarMask()
    with pytest.raises(GrammarError):
        for b in raw: g.step(b)


@pytest.mark.parametrize('prefix', [b'', b' ', b'{', b'{"a', b'{"a":', b'{"a":t', b'[1,',
    b'"\\', b'"\\u1', b'"\xf0\x9f', b'1e-', b'-', b'1.', b'[[[[0'])
def test_finish_json(prefix):
    g = feed(ByteGrammarMask(), prefix)
    raw = prefix + g.finish()
    assert g.complete and g.finish() == b''
    json.loads(raw)


@pytest.mark.parametrize('raw', [b'([{}])', b'"[(]"', b"'''[(]'''", b'"""{[\"x\"]}"""',
    b"'a\\'b'", b'("", [1])', b"[''", b'("""x"', b'"a\\', '("😀'.encode()])
def test_code_completion(raw):
    g = feed(ByteGrammarMask('code'), raw)
    assert balanced(raw + g.finish())


def test_depth_and_mismatch():
    g = feed(ByteGrammarMask(max_depth=2), b'[[')
    assert not g.mask()[123] and not g.mask()[91]
    assert json.loads(b'[[' + g.finish()) == [[]]
    c = feed(ByteGrammarMask('code', max_depth=1), b'(')
    assert not c.mask()[91] and not c.mask()[93]
    assert c.finish() == b')'
    with pytest.raises(GrammarError): ByteGrammarMask('code').step(93)


@pytest.mark.parametrize('mode,prefix,expected', [('answer', b'<ans', b'<answer></answer>'),
    ('answer', b'<answer>x</ans', b'<answer>x</answer>'),
    ('fence', b'``', b'```\n\n```'), ('fence', b'```\nabc\n`', b'```\nabc\n```')])
def test_wrapper_completion(mode, prefix, expected):
    g = feed(ByteGrammarMask(mode), prefix)
    assert prefix + g.finish() == expected
    assert g.complete and set(g.legal_bytes()) == set(b' \t\r\n')


def test_prefix_causality_and_flag_off():
    a = b'{"x":"abc"}'
    b = b'{"x":"xyz"}'
    ga, gb = ByteGrammarMask(), ByteGrammarMask()
    gen = torch.Generator().manual_seed(99)
    for x, y in zip(a, b):
        if x != y: break
        scores = torch.randn(256, generator=gen)
        assert torch.equal(ga.mask(), gb.mask())
        assert torch.equal(mask_logits(scores, ga), mask_logits(scores, gb))
        ga.step(x); gb.step(y)
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        scores = torch.arange(256, dtype=dtype)
        scores[0] = -0.0; scores[1] = float('nan')
        result = mask_logits(scores, ga, enabled=False)
        assert result is scores
        assert torch.equal(result.view(torch.uint8), scores.view(torch.uint8))
    # Returned masks cannot corrupt cached mask tables.
    m = ga.mask(); m.zero_(); assert ga.mask().any()


def test_invalid_inputs():
    with pytest.raises(ValueError): ByteGrammarMask('other')
    with pytest.raises(ValueError): ByteGrammarMask(max_depth=0)
    with pytest.raises(ValueError): mask_logits(torch.zeros(255), ByteGrammarMask())
    with pytest.raises(ValueError): mask_logits(torch.zeros(256, dtype=torch.int32), ByteGrammarMask())


@pytest.mark.parametrize('mode', ['json', 'code', 'answer', 'fence'])
def test_cpu_latency(mode):
    raw = json.dumps({'text': 'abc é 😀' * 16, 'values': list(range(32))}, ensure_ascii=False).encode()
    if mode == 'answer': raw = b'<answer>' + raw + b'</answer>'
    if mode == 'fence': raw = b'```\n' + raw + b'\n```'
    scores = torch.randn(256)
    def run():
        g = ByteGrammarMask(mode)
        for b in raw:
            mask_logits(scores, g)
            g.step(b)
        assert g.complete
    run()
    times = []
    for _ in range(5):
        start = time.perf_counter_ns()
        for _ in range(10): run()
        times.append((time.perf_counter_ns() - start) / (10 * len(raw)) / 1e6)
    median = sorted(times)[2]
    print(f'{mode} CPU mask+apply+step median={median:.6f} ms/byte, samples={times}')
    assert median < 0.1


def test_100_prefix_causality_probes():
    gen = torch.Generator().manual_seed(10000)
    for i in range(100):
        mode = ('json', 'code', 'answer', 'fence')[i % 4]
        first, second = ByteGrammarMask(mode), ByteGrammarMask(mode)
        prefix = bytearray()
        for _ in range(12):
            scores = torch.randn(256, generator=gen)
            b = int(mask_logits(scores, first).argmax())
            first.step(b); prefix.append(b)
        # Advance independent states along the same prefix after preparing
        # two independently selected, different legal future continuations.
        feed(second, prefix)
        scores = torch.randn(256, generator=gen)
        out = mask_logits(scores, first)
        assert torch.equal(first.mask(), second.mask())
        assert torch.equal(out, mask_logits(scores, second))
        choices = sorted(first.legal_bytes())
        first.step(choices[0]); second.step(choices[-1])
        third = feed(ByteGrammarMask(mode), prefix)
        assert torch.equal(out, mask_logits(scores, third))


def test_completion_reserve_at_max_depth():
    g = feed(ByteGrammarMask(max_depth=32), b'[' * 31 + b'{"x":"\\u1')
    suffix = g.finish()
    assert len(suffix) <= 64
    json.loads(b'[' * 31 + b'{"x":"\\u1' + suffix)


def test_paired_unconstrained_syntax_negative_control():
    # Matched exogenous scores, NOT actual language model outputs.
    gen = torch.Generator().manual_seed(171)
    counts = {}
    for mode in ('json', 'code'):
        valid = [0, 0]
        for _ in range(128):
            stream = torch.randn(48, 256, generator=gen)
            baseline = bytes(stream.argmax(dim=-1).tolist())
            g = ByteGrammarMask(mode, max_depth=8)
            constrained = bytearray()
            for scores in stream:
                b = int(mask_logits(scores, g).argmax())
                g.step(b); constrained.append(b)
            constrained.extend(g.finish())
            for arm, raw in enumerate((baseline, bytes(constrained))):
                try:
                    raw.decode('utf-8', errors='strict')
                    if mode == 'json': json.loads(raw)
                    elif not balanced(raw): continue
                except (ValueError, UnicodeError): continue
                valid[arm] += 1
        counts[mode] = valid
        assert valid[1] == 128
        assert valid[0] < valid[1]
    print(f'Matched random-score validity (baseline, masked): {counts}')
