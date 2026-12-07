"""Phase 96 standalone reference: byte-only revision loop, Linux x86-64 sandbox.

No model or torch dependency in the controller. Run this file for a toy demo.
The restricted Python subset is deliberately NOT a general Python runtime.
Unsupported isolation platforms fail closed; never substitute in-process exec.
"""
from __future__ import annotations

import ast
import builtins
import ctypes
import math
import os
import platform
import selectors
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

MAX_OUTPUT = 2048
MAX_SOURCE = 4096
MAX_MEMORY = 128 * 1024 * 1024
MAX_TIMEOUT = 2.0
CHECK_OPEN, CHECK_CLOSE = b"<check>", b"</check>"
RESULT_OPEN, RESULT_CLOSE = b"<result>", b"</result>"
STATUS_OPEN, STATUS_CLOSE = b"<status>", b"</status>"
MAX_STATUS_FRAME = 64
FINAL_OPEN, FINAL_CLOSE = b"<final>", b"</final>"
Status = Literal["ok", "rejected", "error", "timeout", "output_limit",
                 "resource_limit", "isolation_unavailable", "isolation_violation",
                 "worker_failure", "protocol_error"]


@dataclass(frozen=True)
class SandboxResult:
    status: Status
    output: bytes  # exact combined pipe bytes, or valid UTF-8 prefix at the cap
    elapsed_s: float

    @property
    def payload(self) -> bytes:
        # Preserve captured bytes exactly. For a silent failure, supply an explicit
        # controller diagnostic, not a claim that the subprocess printed it.
        if self.output or self.status == "ok":
            return self.output
        return ("SandboxError: " + self.status + "\n").encode("utf-8")


class _PolicyError(Exception):
    pass


class _OutputLimit(BaseException):
    pass


# No arbitrary attribute traversal, dunders, dynamic imports, classes, exceptions
# handlers, async, while, eval, exec, open, input, or filesystem/network modules.
_BUILTINS = frozenset({"abs", "all", "any", "bool", "dict", "divmod", "enumerate",
    "float", "int", "len", "list", "max", "min", "pow", "print", "range", "reversed",
    "round", "set", "sorted", "str", "sum", "tuple", "zip"})
_DENIED_NAMES = frozenset({"open", "eval", "exec", "compile", "input", "getattr",
    "setattr", "delattr", "globals", "locals", "vars", "dir", "type", "object",
    "breakpoint", "help", "exit", "quit", "os", "sys", "subprocess", "socket"})
_MATH = frozenset({"ceil", "floor", "sqrt", "isqrt", "factorial", "gcd", "lcm",
    "log", "log2", "log10", "exp", "sin", "cos", "tan", "pi", "e", "tau",
    "isfinite", "isclose", "comb", "perm", "fabs", "hypot", "prod"})
_METHODS = frozenset({"append", "extend", "items", "keys", "values", "get",
    "count", "index", "sort", "reverse", "split", "join", "strip", "replace",
    "lower", "upper", "startswith", "endswith"})
_ALLOWED_NODES = frozenset({
    ast.Module, ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Name,
    ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Subscript, ast.Slice, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.If, ast.IfExp, ast.For, ast.Break, ast.Continue, ast.Pass, ast.Assert,
    ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Call, ast.keyword,
    ast.Attribute, ast.Import, ast.alias, ast.ListComp, ast.SetComp, ast.DictComp,
    ast.GeneratorExp, ast.comprehension, ast.JoinedStr, ast.FormattedValue,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.LShift, ast.RShift, ast.BitOr, ast.BitXor, ast.BitAnd, ast.Invert,
    ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt,
    ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
})


def _validate(tree: ast.AST) -> None:
    def name_ok(name: str, store: bool = False) -> None:
        if name in _DENIED_NAMES:
            raise _PolicyError("forbidden identifier: " + name)
        if name.startswith("_") or "__" in name:
            raise _PolicyError("private identifiers are forbidden")
        if store and name in (_BUILTINS | {"math"}):
            raise _PolicyError("reserved identifier cannot be rebound")

    for i, node in enumerate(ast.walk(tree)):
        if i >= 1024:
            raise _PolicyError("AST node budget exceeded")
        if type(node) not in _ALLOWED_NODES:
            raise _PolicyError(f"forbidden AST node: {type(node).__name__}")
        if isinstance(node, ast.Name):
            name_ok(node.id, isinstance(node.ctx, ast.Store))
        elif isinstance(node, ast.arg):
            name_ok(node.arg, True)
        elif isinstance(node, ast.FunctionDef):
            name_ok(node.name, True)
            if node.decorator_list:
                raise _PolicyError("decorators are forbidden")
        elif isinstance(node, ast.Import):
            if any(a.name != "math" or a.asname is not None for a in node.names):
                raise _PolicyError("only unaliased 'import math' is permitted")
        elif isinstance(node, ast.Attribute):
            if not isinstance(node.ctx, ast.Load):
                raise _PolicyError("attribute mutation is forbidden")
            if isinstance(node.value, ast.Name) and node.value.id == "math":
                if node.attr not in _MATH:
                    raise _PolicyError("math attribute is not allowlisted")
            elif node.attr not in _METHODS:
                raise _PolicyError("attribute is not allowlisted")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                raise _PolicyError("indirect call syntax is forbidden")
        elif isinstance(node, ast.keyword):
            if node.arg is None:
                raise _PolicyError("keyword unpacking is forbidden")
            name_ok(node.arg)
        elif isinstance(node, ast.comprehension) and node.is_async:
            raise _PolicyError("async is forbidden")
        elif isinstance(node, ast.Dict) and any(k is None for k in node.keys):
            raise _PolicyError("dictionary unpacking is forbidden")


def _supported_platform() -> bool:
    return (sys.platform == "linux" and platform.machine().lower() == "x86_64"
            and ctypes.sizeof(ctypes.c_void_p) == 8 and sys.byteorder == "little")


def _install_linux_filter() -> None:
    """Install a default-kill seccomp BPF allowlist, in the CHILD ONLY.

    Native x86-64 ABI; x32 and other architectures fail closed. No open/read,
    socket, fork/clone, exec, ioctl, ptrace, or filesystem mutation syscalls.
    Only anonymous, non-executable mmap and non-executable mprotect permitted.
    """
    if not _supported_platform():
        raise RuntimeError("unsupported sandbox ABI")

    class Filter(ctypes.Structure):
        _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte),
                    ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint32)]

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Filter))]

    LD, JEQ, JSET, RET = 0x20, 0x15, 0x45, 0x06
    KILL, ALLOW = 0x80000000, 0x7FFF0000
    # seccomp_data: nr @ 0, arch @ 4, args @ 16 (8 bytes each).
    instructions = [(LD, 0, 0, 4), (JEQ, 1, 0, 0xC000003E),
                    (RET, 0, 0, KILL), (LD, 0, 0, 0)]
    # write only to fd 1/2; no other inherited descriptors (Popen close_fds).
    instructions += [(JEQ, 0, 5, 1), (LD, 0, 0, 16), (JEQ, 2, 0, 1),
                     (JEQ, 1, 0, 2), (RET, 0, 0, KILL), (RET, 0, 0, ALLOW)]
    # mmap: PROT_EXEC forbidden, MAP_ANONYMOUS required.
    instructions += [(JEQ, 0, 6, 9), (LD, 0, 0, 32), (JSET, 3, 0, 4),
                     (LD, 0, 0, 40), (JSET, 0, 1, 0x20),
                     (RET, 0, 0, ALLOW), (RET, 0, 0, KILL)]
    # mprotect: PROT_EXEC forbidden.
    instructions += [(JEQ, 0, 4, 10), (LD, 0, 0, 32), (JSET, 1, 0, 4),
                     (RET, 0, 0, ALLOW), (RET, 0, 0, KILL)]
    for nr in (3, 11, 12, 13, 14, 15, 24, 28, 60, 202, 228, 231):
        instructions += [(JEQ, 0, 1, nr), (RET, 0, 0, ALLOW)]
    instructions.append((RET, 0, 0, KILL))
    array = (Filter * len(instructions))(*(Filter(*row) for row in instructions))
    program = Program(len(array), array)
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,
                      ctypes.c_ulong, ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    if prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "no_new_privs failed")
    if prctl(22, 2, ctypes.addressof(program), 0, 0) != 0:  # PR_SET_SECCOMP
        raise OSError(ctypes.get_errno(), "seccomp installation failed")


class _BoundedOutput:
    def __init__(self) -> None:
        self.remaining = MAX_OUTPUT

    def write(self, text: str) -> None:
        raw = text.encode("utf-8", errors="backslashreplace")
        if len(raw) > self.remaining:
            # Never emit a partial UTF-8 codepoint.
            raw = raw[:self.remaining].decode("utf-8", errors="ignore").encode("utf-8")
            if raw:
                os.write(1, raw)
            self.remaining = 0
            raise _OutputLimit
        if raw:
            os.write(1, raw)
        self.remaining -= len(raw)

    def print(self, *values: object, sep: str = " ", end: str = "\n") -> None:
        if not isinstance(sep, str) or not isinstance(end, str):
            raise TypeError("sep and end must be strings")
        for i, value in enumerate(values):
            if i:
                self.write(sep)
            self.write(str(value))
        self.write(end)


def _math_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name != "math" or fromlist or level:
        raise _PolicyError("import denied")
    return math  # preloaded trusted module; no filesystem access


def _diagnostic(exc: BaseException) -> str:
    # Real candidate frame line numbers, no host paths, no linecache filesystem IO.
    lines = ["Traceback (most recent call last):\n"]
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == "<candidate>":
            lines.append(f'  File "<candidate>", line {tb.tb_lineno}\n')
        tb = tb.tb_next
    if isinstance(exc, SyntaxError):
        lines.append(f'  File "<candidate>", line {exc.lineno}\n')
        lines.append(f"SyntaxError: {exc.msg}\n")
    else:
        lines.append(f"{type(exc).__name__}: {exc}\n")
    return "".join(lines)


# Worker exit codes (candidate cannot exit or install handlers).
_CODES = {0: "ok", 10: "rejected", 11: "error", 12: "output_limit",
          13: "resource_limit", 14: "isolation_unavailable"}


def _worker() -> None:
    out = _BoundedOutput()
    try:
        import resource
        if not _supported_platform():
            raise RuntimeError("Linux x86-64 required")
        for limit, value in ((resource.RLIMIT_AS, MAX_MEMORY), (resource.RLIMIT_CORE, 0),
                             (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_NOFILE, 3)):
            _, hard = resource.getrlimit(limit)
            effective = value if hard == resource.RLIM_INFINITY else min(value, hard)
            resource.setrlimit(limit, (effective, effective))
        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        cpu_hard = 2 if hard == resource.RLIM_INFINITY else min(2, hard)
        resource.setrlimit(resource.RLIMIT_CPU, (min(1, cpu_hard), cpu_hard))
        # Read bounded untrusted bytes but do not parse or execute until filter active.
        raw = sys.stdin.buffer.read(MAX_SOURCE + 1)
        _install_linux_filter()
    except BaseException:
        # Failure to establish isolation MUST NOT lead to candidate execution.
        out.write("SandboxError: isolation setup failed\n")
        os._exit(14)
    code = 0
    try:
        if len(raw) > MAX_SOURCE:
            raise _PolicyError("source byte budget exceeded")
        tree = ast.parse(raw.decode("utf-8", errors="strict"), filename="<candidate>", mode="exec")
        _validate(tree)
        safe = {n: getattr(builtins, n) for n in _BUILTINS}
        safe.update(print=out.print, __import__=_math_import)
        scope = {"__builtins__": safe}
        exec(compile(tree, "<candidate>", "exec", dont_inherit=True), scope, scope)
    except _OutputLimit:
        code = 12
    except BaseException as exc:
        code = 10 if isinstance(exc, (_PolicyError, UnicodeError)) else 13 if isinstance(exc, MemoryError) else 11
        try:
            out.write(_diagnostic(exc))
        except _OutputLimit:
            code = 12
        except BaseException:
            code = 13 if isinstance(exc, MemoryError) else 11
    os._exit(code)


class SafePythonSandbox:
    """Fresh restricted subprocess per call. No shell and no silent fallback."""
    def __init__(self, timeout_s: float = MAX_TIMEOUT):
        if not math.isfinite(timeout_s) or not 0 < timeout_s <= MAX_TIMEOUT:
            raise ValueError("timeout_s must be in (0, 2.0]")
        self.timeout_s = timeout_s

    def run(self, source: bytes) -> SandboxResult:
        start = time.monotonic()
        deadline = start + self.timeout_s

        def result(status: Status, data: bytes = b"") -> SandboxResult:
            return SandboxResult(status, data, time.monotonic() - start)

        if not isinstance(source, bytes):
            raise TypeError("candidate must be bytes")
        if len(source) > MAX_SOURCE:
            return result("rejected", b"PolicyError: source byte budget exceeded\n")
        if not _supported_platform():
            return result("isolation_unavailable")
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-B", "-X", "utf8",
                 str(Path(__file__).resolve()), "--worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                cwd="/", env={"LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"},
                close_fds=True, start_new_session=True, bufsize=0,
            )
        except OSError:
            return result("isolation_unavailable")
        captured = bytearray()
        status: Status | None = None
        sent = 0
        try:
            assert proc.stdin is not None and proc.stdout is not None
            os.set_blocking(proc.stdin.fileno(), False)
            os.set_blocking(proc.stdout.fileno(), False)
            with selectors.DefaultSelector() as sel:
                sel.register(proc.stdout, selectors.EVENT_READ)
                if source:
                    sel.register(proc.stdin, selectors.EVENT_WRITE)
                else:
                    proc.stdin.close()
                while sel.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        status = "timeout"
                        break
                    for key, _ in sel.select(remaining):
                        if time.monotonic() >= deadline:
                            status = "timeout"
                            break
                        if key.fileobj is proc.stdin:
                            try:
                                sent += os.write(key.fd, source[sent:])
                            except BrokenPipeError:
                                sent = len(source)
                            except BlockingIOError:
                                continue
                            if sent == len(source):
                                sel.unregister(proc.stdin)
                                proc.stdin.close()
                        else:
                            try:
                                chunk = os.read(key.fd, MAX_OUTPUT + 1 - len(captured))
                            except BlockingIOError:
                                continue
                            if not chunk:
                                sel.unregister(proc.stdout)
                            else:
                                captured.extend(chunk)
                                if len(captured) > MAX_OUTPUT:
                                    status = "output_limit"
                                    break
                    if status is not None:
                        break
            if status is None:
                try:
                    rc = proc.wait(timeout=max(0.0, deadline - time.monotonic()))
                    if time.monotonic() > deadline:
                        status = "timeout"
                    elif rc == -signal.SIGSYS:
                        status = "isolation_violation"
                    elif rc in (-signal.SIGXCPU, -signal.SIGKILL):
                        status = "resource_limit"
                    else:
                        status = _CODES.get(rc, "worker_failure")  # type: ignore[assignment]
                except subprocess.TimeoutExpired:
                    status = "timeout"
        except (OSError, ValueError):
            status = "worker_failure"
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()  # reap; OS scheduling/reaping can extend observed latency
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    stream.close()
        raw = bytes(captured[:MAX_OUTPUT])
        try:
            raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            # Normal worker output is UTF-8. Preserve only the valid prefix on
            # an abnormal worker stream and never label it a successful result.
            raw = raw[:exc.start]
            if status == "ok":
                status = "worker_failure"
        return result(status or "worker_failure", raw)


Mode = Literal["single", "always", "uncertainty"]
Generate = Callable[[bytes], bytes]
Score = Callable[[bytes], float]


@dataclass(frozen=True)
class VerificationEvent:
    round: int
    p_err: float | None
    explicit: bool
    source: bytes | None
    result: SandboxResult
    frame_start: int
    frame_end: int


@dataclass(frozen=True)
class LoopResult:
    answer: bytes
    context: bytes
    events: tuple[VerificationEvent, ...]
    stop_reason: str
    generation_calls: int
    # This deliberately does not imply that the final answer is correct.
    final_answer_verified: bool = False


def _extract(draft: bytes) -> bytes:
    if CHECK_OPEN in draft or CHECK_CLOSE in draft:
        if draft.count(CHECK_OPEN) != 1 or draft.count(CHECK_CLOSE) != 1:
            raise _PolicyError("expected exactly one complete check block")
        left = draft.index(CHECK_OPEN) + len(CHECK_OPEN)
        right = draft.index(CHECK_CLOSE)
        if right < left:
            raise _PolicyError("check delimiters out of order")
        source = draft[left:right]
    elif draft.startswith(b"```python\n") and draft.endswith(b"\n```"):
        source = draft[len(b"```python\n"):-len(b"\n```")]
    elif draft.startswith(FINAL_OPEN):
        raise _PolicyError("no executable candidate in final answer")
    else:
        source = draft  # score-only trigger supports exact raw Python continuation
    if not source.strip():
        raise _PolicyError("empty candidate")
    return source


def _final_body(draft: bytes) -> bytes | None:
    if (draft.startswith(FINAL_OPEN) and draft.endswith(FINAL_CLOSE)
            and draft.count(FINAL_OPEN) == draft.count(FINAL_CLOSE) == 1
            and CHECK_OPEN not in draft and CHECK_CLOSE not in draft):
        return draft[len(FINAL_OPEN):-len(FINAL_CLOSE)]
    return None


class VerificationLoopController:
    """Append-only orchestration, no nn.Module, cache, weights, tokenizer or donor.

    generate receives the current causal prefix and returns ONLY new UTF-8 bytes.
    score receives that prefix plus the completed new draft; no future data.
    max_rounds counts attempted checks, followed by at most one revision each.
    The optional context cap is bytes, not a native model KV-memory proof.
    """
    def __init__(self, sandbox: SafePythonSandbox | None = None, *, tau: float = 0.5,
                 max_rounds: int = 3, context_limit_bytes: int = 16384):
        if not math.isfinite(tau) or not 0 <= tau <= 1:
            raise ValueError("tau must be in [0, 1]")
        if type(max_rounds) is not int or not 0 <= max_rounds <= 3:
            raise ValueError("max_rounds must be an integer in [0, 3]")
        if type(context_limit_bytes) is not int or context_limit_bytes <= 0:
            raise ValueError("positive integer context limit required")
        self.sandbox = sandbox if sandbox is not None else SafePythonSandbox()
        self.tau = tau
        self.max_rounds = max_rounds
        self.context_limit_bytes = context_limit_bytes

    def run(self, prompt: bytes, generate: Generate, score: Score | None = None,
            *, mode: Mode = "uncertainty") -> LoopResult:
        if mode not in ("single", "always", "uncertainty"):
            raise ValueError("unknown mode")
        if mode == "uncertainty" and score is None:
            raise ValueError("uncertainty mode requires a causal score callback")
        if not isinstance(prompt, bytes):
            raise TypeError("prompt must be bytes")
        prompt.decode("utf-8", errors="strict")
        context = prompt
        if len(context) > self.context_limit_bytes:
            raise ValueError("prompt exceeds context budget")
        events: list[VerificationEvent] = []
        calls = 0
        draft = b""

        def finish(reason: str) -> LoopResult:
            final = _final_body(draft)
            return LoopResult(draft if final is None else final, context, tuple(events), reason, calls)

        while True:
            candidate = generate(context)
            calls += 1
            if not isinstance(candidate, bytes):
                raise TypeError("generator must return new bytes")
            candidate.decode("utf-8", errors="strict")
            if len(context) + len(candidate) > self.context_limit_bytes:
                draft = b""
                return finish("context_limit")
            draft = candidate
            context += draft
            if mode == "single":
                return finish("single_shot")
            explicit = CHECK_OPEN in draft or CHECK_CLOSE in draft
            p_err = None
            if mode == "uncertainty":
                assert score is not None
                p_err = float(score(context))
                if not math.isfinite(p_err) or not 0 <= p_err <= 1:
                    raise ValueError("score must be finite and in [0, 1]")
                triggered = explicit or p_err >= self.tau
            else:
                # Always-on checks every draft, except a declared final answer
                # following at least one successful execution (not correctness).
                triggered = not (_final_body(draft) is not None and events
                                 and events[-1].result.status == "ok")
            if not triggered:
                return finish("not_triggered")
            if len(events) >= self.max_rounds:
                return finish("round_limit")
            # Reserve worst-case frame size before invoking any subprocess.
            if len(context) + len(RESULT_OPEN) + MAX_OUTPUT + len(RESULT_CLOSE) + MAX_STATUS_FRAME > self.context_limit_bytes:
                return finish("context_limit")
            source = None
            try:
                source = _extract(draft)
            except _PolicyError as exc:
                checked = SandboxResult("protocol_error", f"PolicyError: {exc}\n".encode("utf-8"), 0.0)
            else:
                checked = self.sandbox.run(source)
            payload = checked.payload
            if len(payload) > MAX_OUTPUT:
                raise RuntimeError("sandbox contract violation: oversized result")
            payload.decode("utf-8", errors="strict")
            # Keep result payload byte-exact. A separate controller-authored
            # status frame prevents partial stdout from looking like success.
            # Never parse these markers out of stdout for control decisions.
            if checked.status != "ok":
                status_frame = STATUS_OPEN + checked.status.encode("ascii") + STATUS_CLOSE
                if len(status_frame) > MAX_STATUS_FRAME:
                    raise RuntimeError("sandbox contract violation: oversized status")
                context += status_frame
            offset = len(context)
            context += RESULT_OPEN + payload + RESULT_CLOSE
            events.append(VerificationEvent(len(events) + 1, p_err, explicit, source,
                                            checked, offset, len(context)))
            if checked.status in ("isolation_unavailable", "isolation_violation", "worker_failure"):
                return finish("sandbox_failed_closed")
            # Only now may the generator observe the tool result.


def toy_generator(prefix: bytes) -> bytes:
    """Deterministic fixture, NOT evidence of learned correction."""
    if prefix.endswith(b"42\n</result>"):
        return b"<final>42</final>"
    if prefix.endswith(b"NameError: name 'missing' is not defined\n</result>"):
        return b"<check>print(6 * 7)</check>"
    if prefix.endswith(b"ZeroDivisionError: integer division or modulo by zero\n</result>"):
        return b"<check>print(missing)</check>"
    return b"<check>print(42 // 0)</check>"


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        _worker()
    elif not sys.argv[1:]:
        demo = VerificationLoopController().run(b"Compute six times seven.\n", toy_generator,
            lambda prefix: 0.1 if prefix.endswith(FINAL_CLOSE) else 0.9)
        print(demo.context.decode("utf-8"))
        print(f"stop={demo.stop_reason}, checks={len(demo.events)}, final={demo.answer!r}")
    else:
        raise SystemExit("usage: python sandbox_verification_loop.py")
