"""Incremental raw-byte decoding constraints; no model or KV modifications.

A valid prefix is not necessarily a complete output. Call finish() at the
sampling budget, or stop only when complete is true. Never treat a byte as EOS.
Instances are per sequence; do not share mutable state between beams.
"""
from functools import lru_cache
import torch

ALL = frozenset(range(256))
WS = frozenset(b' \t\r\n')
DIG = frozenset(b'0123456789')
NZ = DIG - {48}
HEX = frozenset(b'0123456789abcdefABCDEF')
START = frozenset(b'{["-0123456789tfn')
UTF_START = frozenset(range(0xc2, 0xf5))
TEXT = frozenset(range(128)) | UTF_START
JSON_TEXT = (frozenset(range(32, 128)) - {34, 92}) | UTF_START
OPEN = {40: 41, 91: 93, 123: 125}
CLOSE = frozenset(OPEN.values())
QUOTES = frozenset(b"'\"")


class GrammarError(ValueError):
    pass


class ByteGrammarMask:
    """Modes: json, code (lexical balance only), answer, fence.

    JSON accepts RFC 8259 syntax, including escaped surrogate code units as
    allowed by its ABNF. Raw UTF-8 is strictly scalar-valid in every mode.
    Code recognizes single/double/triple quotes, escapes and nested delimiters;
    it is not a language parser and does not recognize comments or raw strings.
    Wrappers use an exact opening and first exact closing sentinel.
    """
    def __init__(self, mode='json', *, max_depth=32):
        if mode not in ('json', 'code', 'answer', 'fence'):
            raise ValueError('unknown mode')
        if not isinstance(max_depth, int) or max_depth < 1:
            raise ValueError('max_depth must be a positive integer')
        self.mode, self.max_depth = mode, max_depth
        self.stack = []
        self.phase = 'value' if mode == 'json' else 'normal'
        self.utf_left, self.utf_lo, self.utf_hi = 0, 128, 191
        self.quote = self.count = self.hex_left = 0
        self.literal = b''
        self.num = ''
        self.key = False
        self.escape = False
        self.opening, self.closing = ((b'<answer>', b'</answer>') if mode == 'answer'
                                      else (b'```\n', b'\n```'))
        self.open_pos = self.close_pos = 0
        self.closed = False

    def _utf(self, b):
        if self.utf_left:
            self.utf_left -= 1
            self.utf_lo, self.utf_hi = 128, 191
        elif b >= 128:
            self.utf_left = 1 if b < 224 else 2 if b < 240 else 3
            self.utf_lo = 160 if b == 224 else 144 if b == 240 else 128
            self.utf_hi = 159 if b == 237 else 143 if b == 244 else 191

    def _value_legal(self):
        return START if len(self.stack) < self.max_depth else START - {91, 123}

    def _after_value(self):
        return (WS | {44, self.stack[-1]}) if self.stack else WS

    def _json_legal(self):
        p = self.phase
        if p == 'string':
            return JSON_TEXT | {34, 92}
        if p == 'escape':
            return frozenset(b'"\\/bfnrtu')
        if p == 'hex':
            return HEX
        if p == 'literal':
            return frozenset({self.literal[0]})
        if p == 'number':
            n = self.num
            if n == 'minus': return DIG
            if n == 'dot' or n == 'sign': return DIG
            if n == 'exp': return DIG | {43, 45}
            end = self._after_value()
            if n == 'zero': return end | {46, 69, 101}
            if n == 'int': return end | DIG | {46, 69, 101}
            if n == 'frac': return end | DIG | {69, 101}
            return end | DIG  # exponent digits
        if p == 'value': return WS | self._value_legal()
        if p == 'array_first': return WS | self._value_legal() | {93}
        if p == 'key_first': return WS | {34, 125}
        if p == 'key': return WS | {34}
        if p == 'colon': return WS | {58}
        if p == 'after': return self._after_value()
        raise AssertionError(p)

    def _json_step(self, b):
        p = self.phase
        if p == 'string':
            if b == 34: self.phase = 'colon' if self.key else 'after'
            elif b == 92: self.phase = 'escape'
            return
        if p == 'escape':
            self.phase = 'hex' if b == 117 else 'string'
            self.hex_left = 4 if b == 117 else 0
            return
        if p == 'hex':
            self.hex_left -= 1
            if not self.hex_left: self.phase = 'string'
            return
        if p == 'literal':
            self.literal = self.literal[1:]
            if not self.literal: self.phase = 'after'
            return
        if p == 'number':
            if b in DIG:
                if self.num == 'minus': self.num = 'zero' if b == 48 else 'int'
                elif self.num == 'dot': self.num = 'frac'
                elif self.num in ('exp', 'sign'): self.num = 'expdigits'
                return
            if b == 46: self.num = 'dot'; return
            if b in (69, 101): self.num = 'exp'; return
            if b in (43, 45): self.num = 'sign'; return
            self.phase = p = 'after'  # reprocess delimiter, not a second byte
        if b in WS: return
        if p in ('key_first', 'key') and b == 34:
            self.key, self.phase = True, 'string'
        elif p == 'colon': self.phase = 'value'
        elif b in (93, 125):
            self.stack.pop(); self.phase = 'after'
        elif p == 'after':
            self.phase = 'key' if self.stack[-1] == 125 else 'value'
        elif b == 34: self.key, self.phase = False, 'string'
        elif b == 123: self.stack.append(125); self.phase = 'key_first'
        elif b == 91: self.stack.append(93); self.phase = 'array_first'
        elif b in (116, 102, 110):
            self.literal = {116: b'rue', 102: b'alse', 110: b'ull'}[b]
            self.phase = 'literal'
        else:
            self.phase = 'number'
            self.num = 'minus' if b == 45 else 'zero' if b == 48 else 'int'

    def _code_normal(self):
        legal = TEXT - CLOSE
        if len(self.stack) >= self.max_depth: legal = legal - frozenset(OPEN)
        return legal | {self.stack[-1]} if self.stack else legal

    def _code_legal(self):
        if self.phase == 'normal': return self._code_normal()
        if self.phase == 'opening2': return self._code_normal() | {self.quote}
        return TEXT  # opening1, single or triple quoted content

    def _code_step(self, b):
        p = self.phase
        if p == 'opening1':
            if b == self.quote: self.phase = 'opening2'; return
            self.phase = p = 'single'
        if p == 'opening2':
            if b == self.quote: self.phase = 'triple'; self.count = 0; return
            self.phase = p = 'normal'
        if p == 'normal':
            if b in OPEN: self.stack.append(OPEN[b])
            elif b in CLOSE: self.stack.pop()
            elif b in QUOTES: self.quote = b; self.phase = 'opening1'
            return
        if self.escape: self.escape = False; self.count = 0; return
        if b == 92: self.escape = True; self.count = 0; return
        if p == 'single' and b == self.quote: self.phase = 'normal'
        elif p == 'triple':
            self.count = self.count + 1 if b == self.quote else 0
            if self.count == 3: self.phase = 'normal'; self.count = 0

    def legal_bytes(self):
        if self.utf_left: return frozenset(range(self.utf_lo, self.utf_hi + 1))
        if self.mode == 'json': return self._json_legal()
        if self.mode == 'code': return self._code_legal()
        if self.open_pos < len(self.opening): return frozenset({self.opening[self.open_pos]})
        if self.closed: return WS
        return TEXT

    def mask(self, device=None):
        """Fresh bool[256], safe for caller mutation."""
        return _cpu_mask(self.legal_bytes()).to(device=device, copy=True)

    def step(self, b):
        if not isinstance(b, int) or b not in self.legal_bytes():
            raise GrammarError(f'illegal byte {b!r} in {self.mode}/{self.phase}')
        if self.utf_left:
            self._utf(b); return
        if self.mode == 'json': self._json_step(b)
        elif self.mode == 'code': self._code_step(b)
        elif self.open_pos < len(self.opening): self.open_pos += 1
        elif not self.closed:
            # Both sentinels have no nonempty proper prefix that is a suffix
            # of another partial match, except a fresh first byte.
            self.close_pos = (self.close_pos + 1 if b == self.closing[self.close_pos]
                              else int(b == self.closing[0]))
            self.closed = self.close_pos == len(self.closing)
        self._utf(b)

    @property
    def complete(self):
        if self.utf_left: return False
        if self.mode == 'json':
            return not self.stack and (self.phase == 'after' or
                self.phase == 'number' and self.num in ('zero', 'int', 'frac', 'expdigits'))
        if self.mode == 'code': return not self.stack and self.phase in ('normal', 'opening2')
        return self.closed

    def _finish_byte(self):
        if self.utf_left: return self.utf_lo
        if self.mode == 'json':
            p = self.phase
            if p == 'number': return 48 if self.num in ('minus','dot','exp','sign') else self.stack[-1]
            if p == 'literal': return self.literal[0]
            if p == 'hex': return 48
            if p == 'escape': return 110
            if p == 'string': return 34
            if p == 'colon': return 58
            if p == 'key': return 34
            if p == 'value': return 48
            if p in ('array_first','key_first','after'): return self.stack[-1]
        if self.mode == 'code':
            if self.escape: return 97
            if self.phase in ('opening1','single','triple'): return self.quote
            return self.stack[-1]
        if self.open_pos < len(self.opening): return self.opening[self.open_pos]
        return self.closing[self.close_pos]

    def finish(self):
        """Consume and return a deterministic legal suffix, beyond sample budget.

        Reserve max_depth + 32 bytes for this operation, or reject a truncated
        response; do not report an incomplete output as syntax-safe.
        """
        suffix = bytearray()
        while not self.complete:
            if len(suffix) >= self.max_depth + 32:
                raise GrammarError('completion reserve exhausted')
            b = self._finish_byte(); self.step(b); suffix.append(b)
        return bytes(suffix)


@lru_cache(maxsize=256)
def _cpu_mask(legal):
    mask = torch.zeros(256, dtype=torch.bool)
    mask[list(legal)] = True
    return mask


def mask_logits(logits, grammar=None, *, enabled=True):
    """One sequence, shape [256]; flag off returns original object unchanged.

    Nonfinite scores are unavailable. If no legal finite scores remain, use
    uniform legal logits (never relax grammar). Invalid shape/dtype fails closed.
    """
    if not enabled or grammar is None: return logits
    if logits.shape != (256,) or not logits.is_floating_point():
        raise ValueError('expected floating [256] logits')
    legal = grammar.mask(logits.device)
    usable = legal & torch.isfinite(logits)
    masked = logits.masked_fill(~usable, float('-inf'))
    fallback = torch.zeros_like(logits).masked_fill(~legal, float('-inf'))
    return torch.where(usable.any(), masked, fallback)
