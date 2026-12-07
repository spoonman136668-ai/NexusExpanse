"""Phase 103: RFC 3629 byte-only decoding constraint, no model imports/hooks."""
from __future__ import annotations

from enum import IntEnum
from functools import lru_cache
from operator import index

import torch


class State(IntEnum):
    ACCEPT = 0
    NEED1 = 1
    NEED2 = 2
    NEED3 = 3
    E0 = 4  # A0..BF: no overlong three-byte sequences
    ED = 5  # 80..9F: no UTF-16 surrogate code points
    F0 = 6  # 90..BF: no overlong four-byte sequences
    F4 = 7  # 80..8F: maximum U+10FFFF


# Number of continuation bytes still required in each state.
_NEED = (0, 1, 2, 3, 2, 2, 3, 3)


def _build_transitions() -> tuple[tuple[int, ...], ...]:
    rows = [[-1] * 256 for _ in State]
    def put(state, lo, hi, target):
        rows[state][lo:hi + 1] = [int(target)] * (hi - lo + 1)
    put(State.ACCEPT, 0x00, 0x7F, State.ACCEPT)
    put(State.ACCEPT, 0xC2, 0xDF, State.NEED1)
    put(State.ACCEPT, 0xE0, 0xE0, State.E0)
    put(State.ACCEPT, 0xE1, 0xEC, State.NEED2)
    put(State.ACCEPT, 0xED, 0xED, State.ED)
    put(State.ACCEPT, 0xEE, 0xEF, State.NEED2)
    put(State.ACCEPT, 0xF0, 0xF0, State.F0)
    put(State.ACCEPT, 0xF1, 0xF3, State.NEED3)
    put(State.ACCEPT, 0xF4, 0xF4, State.F4)
    put(State.NEED1, 0x80, 0xBF, State.ACCEPT)
    put(State.NEED2, 0x80, 0xBF, State.NEED1)
    put(State.NEED3, 0x80, 0xBF, State.NEED2)
    put(State.E0, 0xA0, 0xBF, State.NEED1)
    put(State.ED, 0x80, 0x9F, State.NEED1)
    put(State.F0, 0x90, 0xBF, State.NEED2)
    put(State.F4, 0x80, 0x8F, State.NEED2)
    return tuple(map(tuple, rows))


_TRANSITIONS = _build_transitions()
_CONTROLS = frozenset(range(0x20)) - {9, 10, 13} | {0x7F}


@lru_cache(maxsize=16)
def _tables(device: torch.device, controls: bool):
    # 8 base rows plus 3 shorter-budget ACCEPT rows. Pending states
    # share the base rows, since all allowed bytes consume one continuation.
    rows = [[target >= 0 and not (controls and s == State.ACCEPT and b in _CONTROLS)
             for b, target in enumerate(row)] for s, row in enumerate(_TRANSITIONS)]
    for budget in (1, 2, 3):
        rows.append([legal and 1 + _NEED[_TRANSITIONS[State.ACCEPT][b]] <= budget
                     for b, legal in enumerate(rows[State.ACCEPT])])
    with torch.inference_mode(False), torch.no_grad():
        table = torch.tensor(rows, dtype=torch.bool, device=device)
        # Precompute row views and inverted rows to avoid per-byte allocation.
        return tuple(table.unbind()), tuple((~table).unbind())


class UTF8ValidityMask:
    """One independent state per stream. Tables shared across streams/devices.

    Call mask_logits before selecting a byte, then advance with that byte.
    remaining_bytes includes the next byte. Stop only at can_stop().
    The optional ASCII control-byte policy excludes C0 and DEL except TAB/LF/CR;
    it intentionally does not filter Unicode C1 or other Unicode categories.
    """
    __slots__ = ('enabled', '_disallow_control_bytes', '_state', '_legal', '_illegal')

    def __init__(self, *, enabled: bool = True, disallow_control_bytes: bool = False,
                 device: str | torch.device = 'cpu'):
        self.enabled = bool(enabled)
        self._disallow_control_bytes = bool(disallow_control_bytes)
        self._state = State.ACCEPT
        dev = torch.device(device)
        if dev.type == 'cuda' and dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())
        self._legal, self._illegal = _tables(dev, self.disallow_control_bytes)

    @property
    def disallow_control_bytes(self) -> bool:
        return self._disallow_control_bytes

    @property
    def state(self) -> State:
        return self._state

    def reset(self) -> None:
        self._state = State.ACCEPT

    def can_stop(self) -> bool:
        return not self.enabled or self._state == State.ACCEPT

    def _row(self, remaining_bytes: int | None) -> int:
        if remaining_bytes is None:
            return int(self._state)
        n = index(remaining_bytes)
        if n <= 0 or n < _NEED[self._state]:
            raise ValueError('No feasible next byte within remaining budget; stop or fix caller budget')
        return 7 + n if self._state == State.ACCEPT and n < 4 else int(self._state)

    def legal_mask(self, remaining_bytes: int | None = None) -> torch.Tensor:
        """Independent boolean [256] mask; modifying it cannot poison cached tables."""
        if not self.enabled:
            return torch.ones_like(self._legal[0])
        return self._legal[self._row(remaining_bytes)].clone()

    def mask_logits(self, logits: torch.Tensor, remaining_bytes: int | None = None,
                    *, repair_nonfinite: bool = True) -> torch.Tensor:
        """Out-of-place [256] logit masking. Flag-off returns original object.

        Default repairs malformed logits without ever re-enabling illegal bytes.
        Opt-out fast path requires a finite legal logit and no NaN/+inf in legal
        logits. No host synchronization or model/weight mutation.
        """
        if not self.enabled:
            return logits
        if logits.shape != (256,) or not logits.is_floating_point():
            raise ValueError('Expected floating-point logits of shape [256]')
        row = self._row(remaining_bytes)
        illegal = self._illegal[row]
        if logits.device != illegal.device:
            raise ValueError('Create mask on the same device as logits')
        if not repair_nonfinite:
            return logits.masked_fill(illegal, -torch.inf)
        clean = torch.nan_to_num(logits, nan=-torch.inf, posinf=torch.finfo(logits.dtype).max,
                                 neginf=-torch.inf).masked_fill(illegal, -torch.inf)
        # If all legal logits are -inf/NaN, use a uniform distribution on legal bytes.
        # Illegal bytes remain -inf even in fallback. This is not an unmasked retry.
        fallback = torch.zeros_like(clean).masked_fill(illegal, -torch.inf)
        return torch.where(torch.isfinite(clean).any(), clean, fallback)

    def advance(self, byte: int, remaining_bytes: int | None = None) -> None:
        """Commit emitted byte; invalid transitions raise without changing state."""
        if not self.enabled:
            return
        b = index(byte)
        if not 0 <= b < 256:
            raise ValueError('Byte outside 0..255')
        self._row(remaining_bytes)
        target = _TRANSITIONS[self._state][b]
        if (target < 0 or (self.disallow_control_bytes and self._state == State.ACCEPT
                           and b in _CONTROLS) or
                (remaining_bytes is not None and 1 + _NEED[target] > remaining_bytes)):
            raise ValueError(f'Illegal UTF-8 byte 0x{b:02x} in {self._state.name}')
        self._state = State(target)

    def consume(self, prefix: bytes) -> None:
        """Validate a supplied prefix atomically; no requirement it is complete."""
        old = self._state
        try:
            for b in prefix:
                self.advance(b)
        except (ValueError, TypeError):
            self._state = old
            raise

    def finish(self) -> None:
        """Reject incomplete output. Caller must not return partial code points."""
        if not self.can_stop():
            raise ValueError('Incomplete UTF-8 sequence at output boundary')
