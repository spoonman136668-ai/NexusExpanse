"""Bounded test-time byte search with a pure, deterministic AST interpreter."""
from contextlib import closing, nullcontext
from copy import copy
from dataclasses import dataclass, replace
import ast
import hashlib
import math
import operator
import re
import textwrap
import time
from typing import NamedTuple

import torch

from nexus_expanse.byte_decode import engram_forecast, nucleus_byte
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.expr_verifier import MAX_DEPTH, MAX_NODES, MAX_SOURCE, MAX_VALUE
from nexus_expanse.kv_cache import CausalKVCache
from nexus_expanse.structured_verifiers import MAX_TEXT, STRUCTURED, THINK_CLOSE, THINK_OPEN, final_answer
from nexus_expanse.ttt_lora import TTTOptions, adapted_runtime, fit
from nexus_expanse.unified import NexusExpanseUnified

MAX_CASES = 32
MAX_ARGS = 8
MAX_PROMPT = 16_384
MAX_OUTPUT = MAX_TEXT
MAX_CASE_BYTES = 16_384
MAX_STEPS = 64
STOP_WHITESPACE = b" \t\r\n"
IDENTIFIER = r"[A-Za-z_][A-Za-z_0-9]*"
SIGNATURE = re.compile(rf"(?:^|\n)(def +{IDENTIFIER} *\([^\n]*\) *:)[ \t\r\n]*\Z")
INTEGER = re.compile(rb"[ \t]*([+-]?[0-9]{1,10})[ \r\t]*\Z")
MATH = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
           ast.Gt: operator.gt, ast.GtE: operator.ge}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
PURE = {"abs", "min", "max", "len"}
MATH_NODES = {ast.Constant, ast.BinOp, ast.UnaryOp, *MATH, *UNARY}
PYTHON_NODES = MATH_NODES | {ast.Name, ast.Load, ast.List, ast.Call, ast.IfExp, ast.Not, ast.Compare,
                            ast.BoolOp, ast.And, ast.Or, ast.Subscript, *COMPARE}


class Verification(NamedTuple):
    passed: bool
    passed_tests: int
    total_tests: int
    error: str | None


def _int(value):
    if type(value) is not int or abs(value) > MAX_VALUE:
        raise ValueError("integer outside the verifier bounds")
    return value


def _value(value, depth=0):
    if depth > 3:
        raise ValueError("test value nesting too deep")
    if type(value) is int:
        return _int(value)
    if value is None or type(value) is bool or (type(value) is str and len(value) <= 128):
        return value
    if type(value) is list and len(value) <= 32:
        return [_value(item, depth + 1) for item in value]
    raise ValueError("expected a bounded JSON integer, boolean, null, string, or list")


def _equal(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is list:
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _parse(raw, mode):
    if not 1 <= len(raw) <= MAX_SOURCE or not raw.isascii():
        raise ValueError("expected a bounded ASCII expression or definition")
    try:
        tree = ast.parse(raw, mode=mode)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("invalid verifier syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ValueError("verifier AST node limit exceeded")
    return tree


def _validate(node, names, arithmetic, depth=0):
    allowed = MATH_NODES if arithmetic else PYTHON_NODES
    kind = type(node)
    if depth > MAX_DEPTH or kind not in allowed:
        raise ValueError(f"unsupported verifier syntax: {kind.__name__}")
    if kind is ast.Call:
        if (type(node.func) is not ast.Name or node.func.id not in PURE or node.func.id in names
                or node.keywords or not 1 <= len(node.args) <= MAX_ARGS):
            raise ValueError("unsupported verifier call")
        children = node.args
    else:
        children = ast.iter_child_nodes(node)
    if kind is ast.Name and node.id not in names:
        raise ValueError("unknown verifier name")
    if kind is ast.Constant:
        (_int if arithmetic else _value)(node.value)
    for child in children:
        _validate(child, names, arithmetic, depth + 1)


def _evaluate(root, bindings):
    remaining = MAX_STEPS

    def visit(node):
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise ValueError("verifier evaluation step limit exceeded")
        if type(node) is ast.Constant:
            return node.value
        if type(node) is ast.Name:
            return bindings[node.id]
        if type(node) is ast.BinOp:
            return _int(MATH[type(node.op)](_int(visit(node.left)), _int(visit(node.right))))
        if type(node) is ast.UnaryOp:
            value = visit(node.operand)
            return not value if type(node.op) is ast.Not else _int(UNARY[type(node.op)](_int(value)))
        if type(node) is ast.List:
            return _value([visit(item) for item in node.elts])
        if type(node) is ast.Subscript:
            value = visit(node.value)
            if type(value) not in (str, list):
                raise ValueError("indexing requires a string or list")
            return value[_int(visit(node.slice))]
        if type(node) is ast.Compare:
            left = visit(node.left)
            for op, expression in zip(node.ops, node.comparators, strict=True):
                right = visit(expression)
                if not COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if type(node) is ast.IfExp:
            return visit(node.body if visit(node.test) else node.orelse)
        if type(node) is ast.BoolOp:
            for expression in node.values:
                value = visit(expression)
                if bool(value) == (type(node.op) is ast.Or):
                    return value
            return value
        if type(node) is ast.Call:
            args = [visit(arg) for arg in node.args]
            name = node.func.id
            if name == "len" and len(args) == 1 and type(args[0]) in (str, list):
                return len(args[0])
            if name == "abs" and len(args) == 1:
                return _int(abs(_int(args[0])))
            if name in ("min", "max") and len(args) >= 2:
                return (min if name == "min" else max)(map(_int, args))
            raise ValueError("unsupported pure-call arguments")
        raise ValueError("unsupported verifier node")

    return _value(visit(root))


def _function(code):
    statements = _parse(code, "exec").body  # Parse to AST only. Nothing is compiled or run.
    if len(statements) != 1 or type(statements[0]) is not ast.FunctionDef:
        raise ValueError("expected one plain function")
    fn = statements[0]
    args = fn.args
    if (fn.decorator_list or fn.returns or fn.type_comment or getattr(fn, "type_params", ())
            or args.defaults or args.kwonlyargs or args.posonlyargs or args.vararg or args.kwarg
            or len(args.args) > MAX_ARGS or any(a.annotation or a.type_comment or "__" in a.arg for a in args.args)
            or "__" in fn.name or len(fn.body) != 1 or type(fn.body[0]) is not ast.Return or fn.body[0].value is None):
        raise ValueError("expected a plain function with one return expression")
    names = tuple(a.arg for a in args.args)
    if len(set(names)) != len(names):
        raise ValueError("duplicate verifier parameter")
    return (fn.name, names), fn.body[0].value


def _function_case_value(value, depth=0):
    if depth > 3:
        raise ValueError("test value nesting too deep")
    if type(value) is float and math.isfinite(value) and abs(value) <= MAX_VALUE:
        return value
    if type(value) is list and len(value) <= 32:
        return [_function_case_value(item, depth + 1) for item in value]
    if type(value) is dict and len(value) <= 32 and all(type(k) is str and len(k) <= 128 for k in value):
        return {key: _function_case_value(item, depth + 1) for key, item in value.items()}
    return _value(value, depth)


def _cases(rows, arity, *, convert=_value):
    if type(rows) is not list or not 1 <= len(rows) <= MAX_CASES:
        raise ValueError(f"expected 1..{MAX_CASES} verifier test cases")
    verified = []
    for row in rows:
        if type(row) is not dict or set(row) != {"args", "expected"} or type(row["args"]) is not list or len(row["args"]) != arity:
            raise ValueError("each test requires args matching the signature and an expected value")
        verified.append((tuple(convert(value) for value in row["args"]), convert(row["expected"])))
    return tuple(verified)


def scratchpad_verifier(verify):
    def check(raw):
        if not raw.startswith(THINK_OPEN):
            return verify(raw)
        answer = final_answer(raw)
        if answer is None:
            return Verification(False, 0, verify(b"").total_tests, "unterminated think block")
        return verify(answer)

    return check


def function_sources(code, header, continuation):
    body = textwrap.dedent(code).strip()
    if body.startswith("def "):
        return body, None
    return header + "\n" + textwrap.indent(body, "    "), header + continuation + code


def make_verifier(kind, prompt, tests=None, *, spec=None, allow_think=False):
    """Bind the bounded task once and return a pure continuation verifier."""
    verify = _make_verifier(kind, prompt, tests, spec=spec)
    return scratchpad_verifier(verify) if allow_think else verify


def _make_verifier(kind, prompt, tests, *, spec):
    if type(prompt) is not bytes or not 1 <= len(prompt) <= MAX_PROMPT:
        raise ValueError("expected a bounded raw-byte prompt")
    if kind in STRUCTURED:
        if tests is not None:
            raise ValueError("structured verifiers require a spec rather than test cases")
        check = STRUCTURED[kind](spec)
        return lambda candidate: Verification(*check(candidate))
    if spec is not None:
        raise ValueError("arithmetic and Python verifiers do not use a structured spec")
    if kind == "arithmetic":
        line = prompt.rstrip().rsplit(b"\n", 1)[-1]
        if not line.endswith(b"=") or tests is not None:
            raise ValueError("arithmetic requires a final equation and no test cases")
        expression = _parse(line[:-1].strip(), "eval").body
        _validate(expression, (), True)
        try:
            expected = _evaluate(expression, {})
        except ArithmeticError as exc:
            raise ValueError("invalid arithmetic equation") from exc

        def verify(candidate):
            match = INTEGER.fullmatch(candidate.split(b"\n", 1)[0])
            passed = match is not None and int(match[1]) == expected
            return Verification(passed, int(passed), 1, None if match else "expected one integer on the first line")

        return verify
    if kind not in ("python_fn", "python_expr"):
        raise ValueError("unsupported verifier")
    prompt_text = prompt.decode("ascii", errors="replace")
    match = SIGNATURE.search(prompt_text)
    if not match:
        raise ValueError("Python verifier prompt must end in a plain def signature")
    header = match[1]
    signature, _ = _function(header + "\n    return None")
    names = signature[1]
    extended_cases = False
    try:
        cases = _cases(tests, len(names))
    except ValueError:
        if kind != "python_fn":
            raise
        cases = _cases(tests, len(names), convert=_function_case_value)
        extended_cases = True

    def verify(candidate):
        total = len(cases)
        try:
            if not 1 <= len(candidate) <= MAX_OUTPUT:
                raise ValueError("expected a bounded byte continuation")
            code = candidate.decode("ascii")
            if kind == "python_expr":
                expression = _parse(code.strip(), "eval").body
                _validate(expression, names, False)
            else:
                source, alternative = function_sources(code, header, prompt_text[match.end(1):])
                try:
                    actual, expression = _function(source)
                except ValueError as exc:
                    return _verify_function(source, alternative, signature, cases, legacy_error=str(exc))
                if actual != signature:
                    raise ValueError("candidate signature does not match the task")
                try:
                    _validate(expression, names, False)
                except ValueError as exc:
                    return _verify_function(source, alternative, signature, cases, legacy_error=str(exc))
                if extended_cases:
                    return _verify_function(source, alternative, signature, cases)
        except (UnicodeError, ValueError) as exc:
            return Verification(False, 0, total, str(exc))
        passed, error = 0, None
        for inputs, expected in cases:
            try:
                passed += _equal(_evaluate(expression, dict(zip(names, inputs, strict=True))), expected)
            except (ArithmeticError, IndexError, TypeError, ValueError) as exc:
                if error is None:
                    error = str(exc)
        return Verification(passed == total, passed, total, error)

    return verify


def _verify_function(source, alternative, signature, cases, *, legacy_error=None):
    from nexus_expanse.python_fn_sandbox import REJECTED, run_function

    passed, error = run_function(source, alternative, signature, cases)
    if error == REJECTED and legacy_error is not None:
        error = legacy_error
    return Verification(passed == len(cases), passed, len(cases), error)


@dataclass(frozen=True)
class ByteCandidate:
    raw: bytes
    logprob: float
    verification: Verification
    seconds: float
    monitor: dict | None = None
    repairs_applied: int | None = None
    inline: dict | None = None


@dataclass(frozen=True)
class SearchResult:
    candidates: tuple[ByteCandidate, ...]
    donor_forward_calls: int
    process: dict | None = None
    branching: dict | None = None

    @property
    def decoded_byte_count(self):
        if self.branching is not None:
            return self.branching["decoded_bytes"]
        return sum(len(candidate.raw) for candidate in self.candidates)

    @property
    def selected(self):
        if self.process is not None:
            return self.candidates[self.process["selected_index"]]
        return max(self.candidates, key=lambda c: (c.verification.passed, c.logprob))


def merged_branching(runs):
    records = [run.branching for run in runs if getattr(run, "branching", None) is not None]
    if not records:
        return None
    return dict(decoded_bytes=sum(run.decoded_byte_count for run in runs), rollouts=records)


def _after_leading_stop(raw, stop):
    """Drop blank preamble only when it contained an ignored delimiter."""
    answer = raw.lstrip(STOP_WHITESPACE)
    return answer if stop in raw[:len(raw) - len(answer)] else raw


def verification_input(raw, stop):
    return _after_leading_stop(raw, stop) if not stop.strip(STOP_WHITESPACE) else raw


def ungraded_candidate(_raw):
    return Verification(False, 0, 0, None)


def process_selection(candidates, stop):
    from nexus_expanse.process_verifier import select_process

    proposals = [(verification_input(candidate.raw, stop), candidate.logprob) for candidate in candidates]
    _, report = select_process(proposals, repair=candidates[0].repairs_applied is not None)
    for candidate, evidence in zip(candidates, report["candidates"], strict=True):
        if candidate.repairs_applied is not None:
            evidence["repairs_applied"] = candidate.repairs_applied
    return report


def grade_process(result, verify, stop):
    from nexus_expanse.process_verifier import process_answer

    report = process_selection(result.candidates, stop)
    index = report["selected_index"]
    # The reference grader runs once, after the choice is fixed.
    selected = verify(process_answer(verification_input(result.candidates[index].raw, stop)))
    candidates = list(result.candidates)
    candidates[index] = replace(candidates[index], verification=selected)
    return replace(result, candidates=tuple(candidates), process=report)


class _Continuation:
    """One candidate's output and stop state, shared by both decode paths."""

    def __init__(self, stop_bytes, allow_think):
        self.stop = stop_bytes
        self.whitespace_stop = not stop_bytes.strip(STOP_WHITESPACE)
        self.allow_think = allow_think
        self.output = bytearray()
        self.logprob = 0.0
        self.deferred_stop = None

    def observe(self, byte, probability):
        self.output.append(byte)
        self.logprob += math.log(float(probability))
        candidate = _after_leading_stop(self.output, self.stop) if self.whitespace_stop else self.output
        if self.allow_think and len(candidate) < len(THINK_OPEN) and THINK_OPEN.startswith(candidate):
            # Retain a possible stop if this prefix later proves untagged.
            if self.deferred_stop is None and candidate.endswith(self.stop):
                self.deferred_stop = (bytes(self.output), self.logprob)
            return False
        if self.deferred_stop is not None and not candidate.startswith(THINK_OPEN):
            return True
        self.deferred_stop = None
        if self.allow_think and self.whitespace_stop and candidate.startswith(THINK_OPEN):
            _, closed, tail = candidate[len(THINK_OPEN):].partition(THINK_CLOSE)
            if not closed:
                return False
        else:
            tail = final_answer(candidate) if self.allow_think else candidate
        return (tail is not None and tail.endswith(self.stop)
                and (not self.whitespace_stop or bool(tail.strip(STOP_WHITESPACE))))

    def finish(self):
        if self.deferred_stop is not None:
            return self.deferred_stop
        return bytes(self.output), self.logprob


def _sample(probabilities, temperature, top_p, generator):
    if generator is None:
        return int(probabilities.argmax())
    return nucleus_byte(probabilities.log(), temperature, top_p, generator)


class VerifiedByteSearch:
    """Greedy then seeded nucleus proposals from isolated candidate cursors."""

    def __init__(self, snapshot, *, expected_sha256=None, device="cpu", always_wake=False,
                 no_episodic=False, engram=None, engram_alpha=0.35, adapt=False, batch_candidates=True,
                 monitor_factory=None, fast_kv_cache=False, kv_evict_stride=1, fast_bf16_decode=False,
                 inline_tools=False, max_inline_tools=3, data_firewall=False,
                 entropy_branching=False, branch_entropy_threshold=1.0, branch_boundary_only=True,
                 ttt_steps=0, ttt_rank=8, ttt_lr=1e-3):
        if type(snapshot) is not bytes or not 1 <= len(snapshot) <= NexusExpanseUnified.SNAPSHOT_LIMIT:
            raise ValueError("expected a bounded unified snapshot")
        self.snapshot_sha256 = hashlib.sha256(snapshot).hexdigest()
        if expected_sha256 is not None and expected_sha256.lower() != self.snapshot_sha256:
            raise ValueError("snapshot SHA-256 mismatch")
        if not math.isfinite(engram_alpha) or not 0 <= engram_alpha <= 0.9:
            raise ValueError("engram alpha must be finite and in [0.0, 0.9]")
        self.snapshot = snapshot
        self.device = device
        self.always_wake = always_wake
        self.no_episodic = no_episodic
        self.adapt = adapt
        self.batch_candidates = batch_candidates
        self.monitor_factory = monitor_factory
        if type(max_inline_tools) is not int or max_inline_tools < 0:
            raise ValueError("max_inline_tools must be a nonnegative integer")
        self.inline_tools, self.max_inline_tools = inline_tools, max_inline_tools
        self.data_firewall = data_firewall
        if type(kv_evict_stride) is not int or kv_evict_stride < 1:
            raise ValueError("KV eviction stride must be a positive integer")
        self.decode_options = (dict(fast_kv_cache=fast_kv_cache, kv_evict_stride=kv_evict_stride,
                                    fast_bf16_decode=fast_bf16_decode)
                               if fast_kv_cache or kv_evict_stride != 1 or fast_bf16_decode else {})
        if entropy_branching and (not math.isfinite(branch_entropy_threshold) or not 0 <= branch_entropy_threshold <= 8):
            raise ValueError("branch entropy threshold must be finite and in 0..8 bits")
        self.entropy_branching = entropy_branching
        self.branch_entropy_threshold = branch_entropy_threshold
        self.branch_boundary_only = branch_boundary_only
        self.engram = engram
        self.engram_alpha = engram_alpha
        self.ttt = TTTOptions(ttt_steps, ttt_rank, ttt_lr)
        self._prompt_adapter = None
        self._prompt_fitted = False

    def _restore(self):
        model = NexusExpanseUnified.restore(self.snapshot, fast_decode=True, decode_device=self.device,
                                             **self.decode_options)
        model.no_episodic = self.no_episodic
        if self.always_wake:
            model.reader.minimum_probability = 2.0
        return model

    def for_prompt(self, prompt):
        if not self.ttt.steps or self._prompt_fitted:
            return self
        if type(prompt) is not bytes or not 1 <= len(prompt) <= MAX_PROMPT:
            raise ValueError("expected a bounded raw-byte prompt")
        engine = copy(self)
        with forbid_donor_forward():
            model = self._restore()
            engine._prompt_adapter = fit(getattr(model.stream, "model", None), prompt, self.ttt)
        engine._prompt_fitted = True
        return engine

    def _prompt_runtime(self, prompt):
        return adapted_runtime(self._restore(), prompt, self.ttt, self._prompt_adapter, fitted=self._prompt_fitted)

    def _forecasts(self, prompt, tap=None):
        with self._prompt_runtime(prompt) as model, (tap.attach(model) if tap is not None else nullcontext()):
            forecast = model.prefill(prompt, adapt=self.adapt)
            store = self.engram
            suffix = prompt[-store.max_order:] if store is not None else b""
            while True:
                probabilities = forecast.mixed
                if store is not None:
                    probabilities, _ = engram_forecast(probabilities, suffix, store, self.engram_alpha)
                byte = yield probabilities
                forecast = model.step(byte, adapt=self.adapt)
                if store is not None:
                    suffix = (suffix + bytes((byte,)))[-store.max_order:]

    def forecast_trace(self, prompt, observed):
        """Score after prefill and each supplied byte, for causal checks."""
        if type(prompt) is not bytes or not 1 <= len(prompt) <= MAX_PROMPT:
            raise ValueError("expected a bounded raw-byte prompt")
        if type(observed) is not bytes or len(observed) > MAX_OUTPUT:
            raise ValueError("expected a bounded observed continuation")
        with forbid_donor_forward(), closing(self._forecasts(prompt)) as trace:
            return torch.stack([next(trace), *(trace.send(byte) for byte in observed)])

    def run(self, prompt, verifier, *, candidates=16, max_bytes=128, temperature=0.7, top_p=0.9,
            seed=42, stop_bytes=b"\n", allow_think=False, candidate_offset=None,
            process_repair=False, max_repairs=2, preserve_leading_indent=False):
        if type(prompt) is not bytes or not 1 <= len(prompt) <= MAX_PROMPT:
            raise ValueError("expected a bounded raw-byte prompt")
        if (type(candidates) is not int or not 1 <= candidates <= 64 or type(max_bytes) is not int
                or not 1 <= max_bytes <= MAX_OUTPUT or type(seed) is not int
                or type(stop_bytes) is not bytes or not 1 <= len(stop_bytes) <= 16):
            raise ValueError("invalid byte search bounds")
        if (not math.isfinite(temperature) or temperature < 0 or (candidates > 1 and temperature == 0)
                or not math.isfinite(top_p) or not 0 < top_p <= 1):
            raise ValueError("sampling requires positive temperature and top-p in (0, 1]")
        if process_repair and (type(max_repairs) is not int or max_repairs < 0):
            raise ValueError("max_repairs must be a nonnegative integer")
        allow_think = allow_think or process_repair
        offset = 0 if candidate_offset is None else candidate_offset
        if type(offset) is not int or not 0 <= offset <= 64 - candidates:
            raise ValueError("invalid candidate offset")
        if self.entropy_branching:
            from nexus_expanse.entropy_branching import MAX_BRANCHES

            if offset + candidates > MAX_BRANCHES:
                raise ValueError("entropy branching supports at most 8 candidates")
        engine = self.for_prompt(prompt)
        generators = [None if index == 0 else torch.Generator().manual_seed((seed + index) % 2**64)
                      for index in range(offset, offset + candidates)]
        with forbid_donor_forward() as guard:
            rows = None
            inline_states = []
            branching = None
            if self.entropy_branching:
                from nexus_expanse.entropy_branching import decode

                rows, inline_states, branching = decode(
                    engine, prompt, max_bytes, stop_bytes, temperature, top_p, generators, allow_think, offset,
                )
            elif (candidate_offset is None and self.batch_candidates and candidates > 1
                    and self.always_wake and self.no_episodic and not self.adapt and not self.inline_tools):
                try:
                    rows = engine._batch(prompt, max_bytes, stop_bytes, temperature, top_p, generators, allow_think)
                except torch.cuda.OutOfMemoryError:
                    # The batch has no external mutations. Retry at the original serial footprint.
                    rows = None
            if rows is None:
                rows = []
                for generator in generators:
                    start = time.perf_counter()
                    monitor = None if self.monitor_factory is None else self.monitor_factory()
                    options = {} if monitor is None else {"monitor": monitor}
                    if self.inline_tools:
                        from nexus_expanse.inline_tools import InlineTools
                        state = InlineTools(self.max_inline_tools, data_firewall=self.data_firewall)
                        if self.data_firewall:
                            state.prepare(prompt)
                        inline_states.append(state)
                        options["inline_state"] = state
                    raw, logprob = engine._proposal(prompt, max_bytes, stop_bytes, temperature, top_p, generator,
                                                  allow_think=allow_think, **options)
                    rows.append((raw, logprob, time.perf_counter() - start, None if monitor is None else monitor.report()))
            proposals = []
            repair_bytes = [] if branching is not None else None
            for index, (raw, logprob, seconds, *telemetry) in enumerate(rows):
                start = time.perf_counter()
                monitor_report = telemetry[0] if telemetry else None
                count = None
                if process_repair:
                    raw, logprob, monitor_report, count = engine._repair(
                        prompt, raw, logprob, monitor_report, max_bytes, stop_bytes, max_repairs, allow_think,
                        inline_states[index] if self.inline_tools else None,
                        **({"work": repair_bytes} if repair_bytes is not None else {}))
                if self.inline_tools and self.data_firewall:
                    inline_states[index].finish(raw)
                verification = (ungraded_candidate(raw) if process_repair else
                                verifier(raw if preserve_leading_indent else verification_input(raw, stop_bytes)))
                proposals.append(ByteCandidate(raw, logprob, verification, seconds + (time.perf_counter() - start),
                                               monitor_report, count,
                                               dict(inline_tool_calls=inline_states[index].calls,
                                                    inline_tool_errors=inline_states[index].errors,
                                                    **({"firewall_events": inline_states[index].firewall_events}
                                                       if self.data_firewall else {}))
                                               if self.inline_tools else None))
        if branching is not None:
            branching["decoded_bytes"] += sum(repair_bytes)
            branching["repair_bytes"] = sum(repair_bytes)
        result = SearchResult(tuple(proposals), guard.donor_forward_calls, branching=branching)
        return grade_process(result, verifier, stop_bytes) if process_repair else result

    def _repair(self, prompt, raw, logprob, monitor_report, length, stop, limit, allow_think, inline_state=None, *, work=None):
        from nexus_expanse.process_verifier import first_false_rhs

        count = 0
        while count < limit:
            patch = first_false_rhs(raw)
            if patch is None:
                break
            start, _, replacement, close = patch
            prefix = raw[:start] + replacement + close
            if len(prefix) > length:
                break
            monitor = None if self.monitor_factory is None else self.monitor_factory()
            raw, logprob = self._proposal(prompt, length, stop, 0, 1, None, allow_think=allow_think,
                                          monitor=monitor, prefix=prefix,
                                          **({"inline_state": inline_state} if inline_state is not None else {}),
                                          **({"work": work} if work is not None else {}))
            monitor_report = None if monitor is None else monitor.report()
            count += 1
        return raw, logprob, monitor_report, count

    def _batch(self, prompt, length, stop_bytes, temperature, top_p, generators, allow_think):
        start = time.perf_counter()
        with self._prompt_runtime(prompt) as model:
            if not isinstance(model.stream, CausalKVCache):
                return None
            if self.monitor_factory is None:
                return self._batch_decode(model, prompt, length, stop_bytes, temperature, top_p, generators, allow_think, start)

            from nexus_expanse.self_monitor import HiddenTap

            with HiddenTap().attach(model) as tap:
                monitors = [self.monitor_factory() for _ in generators]
                return self._batch_decode(model, prompt, length, stop_bytes, temperature, top_p, generators, allow_think, start,
                                          tap=tap, monitors=monitors)

    def _batch_decode(self, model, prompt, length, stop_bytes, temperature, top_p, generators, allow_think, start,
                      *, tap=None, monitors=None):
        forecast = model.prefill(prompt, adapt=False)
        # CPU BLAS may choose different kernels when the matrix geometry changes.
        # Keep the scalar greedy cursor so even near-ties use generate's exact logits.
        offset = int(model.stream.device.type == "cpu")
        hidden = [None] * len(generators) if tap is None else [tap.current()] * len(generators)
        batch = (model.stream.fork_candidates(len(generators) - offset, max_appends=length - 1)
                 if length > 1 else None)
        drafts = [_Continuation(stop_bytes, allow_think) for _ in generators]
        probabilities = [forecast.mixed] * len(drafts)
        results = [None] * len(drafts)
        store = self.engram
        context = prompt[-store.max_order:] if store is not None else b""

        for pos in range(length):
            # Retired lanes receive a dummy byte so tensor geometry stays fixed.
            observed = [0] * len(drafts)
            for k, draft in enumerate(drafts):
                if results[k] is not None:
                    continue
                probs = probabilities[k]
                if store is not None:
                    suffix = context + bytes(draft.output[-store.max_order:])
                    probs, _ = engram_forecast(probs, suffix, store, self.engram_alpha)
                byte = _sample(probs, temperature, top_p, generators[k])
                observed[k] = byte
                if monitors is not None:
                    monitors[k].observe(byte, probs, hidden[k])
                if draft.observe(byte, probs[byte]) or pos + 1 == length:
                    result = (*draft.finish(), time.perf_counter() - start)
                    results[k] = result if monitors is None else (*result, monitors[k].report())
            if all(row is not None for row in results):
                return results
            if offset and results[0] is None:
                probabilities[0] = model.step(observed[0], adapt=False).mixed
                if tap is not None:
                    hidden[0] = tap.current()
            if any(row is None for row in results[offset:]):
                probabilities[offset:] = batch.append(observed[offset:]).double().softmax(-1).cpu().unbind()
                if tap is not None:
                    hidden[offset:] = tap.rows.unbind()
        raise AssertionError("candidate batch exceeded the byte budget")

    def _proposal(self, prompt, length, stop_bytes, temperature, top_p, generator, *, allow_think=False,
                  monitor=None, prefix=b"", inline_state=None, work=None):
        draft = _Continuation(stop_bytes, allow_think)
        if monitor is None:
            forecasts = self._forecasts(prompt)
        else:
            from nexus_expanse.self_monitor import HiddenTap

            tap = HiddenTap()
            forecasts = self._forecasts(prompt, tap)
        with closing(forecasts) as trace:
            probs = next(trace)
            pending = bytearray()
            for pos in range(length):
                forced = pos < len(prefix)
                injected = bool(pending) and not forced
                byte = prefix[pos] if forced else pending.pop(0) if injected else _sample(probs, temperature, top_p, generator)
                if monitor is not None:
                    monitor.observe(byte, probs, tap.current())
                # A forced byte may have zero model probability after softmax underflow.
                probability = 1.0 if injected else max(float(probs[byte]), math.ulp(0.0)) if forced else probs[byte]
                stopped = draft.observe(byte, probability)
                if inline_state is not None and not forced and not injected:
                    pending.extend(inline_state.trigger(bytes(draft.output), length - pos - 1))
                    if pending or inline_state.in_block(bytes(draft.output)):
                        stopped = False
                if (stopped and pos + 1 >= len(prefix)) or pos + 1 == length:
                    break
                probs = trace.send(byte)
        if work is not None:
            work.append(len(draft.output))
        return draft.finish()
