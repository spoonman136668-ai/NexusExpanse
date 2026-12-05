"""Causal entropy-triggered continuations from an exact in-memory cursor fork."""

from contextlib import nullcontext
from copy import copy, deepcopy
import math
import time
from weakref import proxy

import torch

from nexus_expanse.boundary_compute import BoundaryKVCache, STRUCTURAL
from nexus_expanse.byte_decode import engram_forecast
from nexus_expanse.inline_tools import InlineTools
from nexus_expanse.kv_cache import CausalKVCache
from nexus_expanse.self_monitor import HiddenTap
from nexus_expanse.verified_search import _Continuation, _sample

MAX_BRANCHES = 8


@torch.inference_mode()
def fork_runtime(runtime, *, adapt):
    """Share frozen weights and clone every cursor that a continuation can change."""
    fork = copy(runtime)
    stream = copy(runtime.stream)
    if isinstance(stream, (CausalKVCache, BoundaryKVCache)):
        stream.kv = [tuple(tensor.clone() for tensor in pair) for pair in stream.kv]
        if isinstance(stream, CausalKVCache):
            stream.history = copy(stream.history)
            stream.active = stream.active.copy()
        else:
            stream.boundary_positions = copy(stream.boundary_positions)
            # The carried hidden state is only replaced, never mutated.
    else:
        def clone_state(entry):
            if isinstance(entry, torch.Tensor):
                return entry.clone()
            return tuple(clone_state(value) for value in entry)

        states = clone_state(stream.states)
        stream.states = list(states) if isinstance(stream.states, list) else states
        if hasattr(stream, "history"):
            stream.history = copy(stream.history)
    fork.stream = stream
    fork.reader = copy(runtime.reader)
    fork.reader.cache = stream
    fork.reader.model = proxy(fork)
    fork.reader.events = copy(runtime.reader.events)
    fork._history = copy(runtime._history)
    if adapt and not runtime.no_episodic:
        fork.episodic = deepcopy(runtime.episodic)
        fork.arbitrator = deepcopy(runtime.arbitrator)
    return fork


class _Lane:
    def __init__(self, engine, model, prompt, stop, allow_think):
        self.model = model
        self.engram = engine.engram
        self.engram_alpha = engine.engram_alpha
        self.adapt = engine.adapt
        self.suffix = prompt[-self.engram.max_order:] if self.engram is not None else b""
        self.last_byte = prompt[-1]
        self.draft = _Continuation(stop, allow_think)
        self.inline = InlineTools(engine.max_inline_tools, data_firewall=engine.data_firewall) if engine.inline_tools else None
        if self.inline is not None and engine.data_firewall:
            self.inline.prepare(prompt)
        self.pending = bytearray()
        self.monitor = None if engine.monitor_factory is None else engine.monitor_factory()
        self.tap = None if self.monitor is None else HiddenTap()
        with self.capture():
            self.forecast = self.model.prefill(prompt, adapt=self.adapt)

    def capture(self):
        return nullcontext() if self.tap is None else self.tap.attach(self.model)

    def fork(self):
        fork = copy(self)
        fork.model = fork_runtime(self.model, adapt=self.adapt)
        fork.draft = deepcopy(self.draft)
        fork.pending = self.pending.copy()
        fork.inline = deepcopy(self.inline)
        if self.monitor is not None:
            artifact = getattr(self.monitor, "artifact", None)
            fork.monitor = deepcopy(self.monitor, {id(artifact): artifact})
            fork.tap = HiddenTap()
            fork.tap.rows = self.tap.rows
        return fork

    def probabilities(self):
        probs = self.forecast.mixed
        if self.engram is not None:
            probs, _ = engram_forecast(probs, self.suffix, self.engram, self.engram_alpha)
        return probs

    def at_boundary(self):
        stream = self.model.stream
        if isinstance(stream, BoundaryKVCache):
            return stream.position > 0 and stream.last_boundary == stream.position - 1
        return self.last_byte in STRUCTURAL

    def advance(self, probs, byte, length):
        injected = bool(self.pending)
        if injected:
            byte = self.pending.pop(0)
        if self.monitor is not None:
            self.monitor.observe(byte, probs, self.tap.current())
        stopped = self.draft.observe(byte, 1.0 if injected else probs[byte])
        if self.inline is not None and not injected:
            raw = bytes(self.draft.output)
            self.pending.extend(self.inline.trigger(raw, length - len(raw)))
            if self.pending or self.inline.in_block(raw):
                stopped = False
        if stopped or len(self.draft.output) == length:
            return True
        self.forecast = self.model.step(byte, adapt=self.adapt)
        self.last_byte = byte
        if self.engram is not None:
            self.suffix = (self.suffix + bytes((byte,)))[-self.engram.max_order:]
        return False

    def result(self, seconds):
        return (*self.draft.finish(), seconds, None if self.monitor is None else self.monitor.report())


def decode(engine, prompt, length, stop, temperature, top_p, generators, allow_think, offset):
    with engine._prompt_runtime(prompt) as model:
        return _decode(engine, model, prompt, length, stop, temperature, top_p, generators, allow_think, offset)


def _decode(engine, model, prompt, length, stop, temperature, top_p, generators, allow_think, offset):
    started = time.perf_counter()
    trunk = _Lane(engine, model, prompt, stop, allow_think)
    qualifying_entropy = None
    choices = None
    with trunk.capture():
        while True:
            probs = trunk.probabilities()
            if ((len(generators) > 1 or offset) and not trunk.pending
                    and (not engine.branch_boundary_only or trunk.at_boundary())):
                entropy = float(-torch.special.xlogy(probs, probs).sum() / math.log(2))
                if entropy >= engine.branch_entropy_threshold:
                    ranked = probs.argsort(descending=True, stable=True)
                    alternatives = ranked[probs[ranked] > 0].tolist()
                    if len(alternatives) > 1:
                        choices = alternatives
                        qualifying_entropy = entropy
                        break
            if trunk.advance(probs, int(probs.argmax()), length):
                row = trunk.result(time.perf_counter() - started)
                size = len(trunk.draft.output)
                return ([row] * len(generators), [deepcopy(trunk.inline) for _ in generators],
                        dict(decoded_bytes=size, shared_prefix_bytes=size, fork_position=None, entropy_bits=None,
                             prompt_prefills=1, kv_forks=0))

    shared = len(trunk.draft.output)
    rows, tools = [], []
    decoded = shared
    for index, generator in enumerate(generators):
        lane = trunk if index == len(generators) - 1 else trunk.fork()
        first = choices[(offset + index) % len(choices)]
        with lane.capture():
            stopped = lane.advance(probs, first, length)
            while not stopped:
                next_probs = lane.probabilities()
                byte = 0 if lane.pending else _sample(next_probs, temperature, top_p, generator)
                stopped = lane.advance(next_probs, int(byte), length)
        rows.append(lane.result(time.perf_counter() - started))
        tools.append(lane.inline)
        decoded += len(lane.draft.output) - shared
    return rows, tools, dict(decoded_bytes=decoded, shared_prefix_bytes=shared, fork_position=shared,
                             entropy_bits=qualifying_entropy, prompt_prefills=1, kv_forks=len(generators) - 1)
