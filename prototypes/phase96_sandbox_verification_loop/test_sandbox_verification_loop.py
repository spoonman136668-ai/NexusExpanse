"""Offline tests. Kernel cases require Linux x86-64; Windows fails closed."""
import math
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

import sandbox_verification_loop as phase
from sandbox_verification_loop import (
    CHECK_OPEN, CHECK_CLOSE, RESULT_OPEN, RESULT_CLOSE, MAX_OUTPUT, MAX_SOURCE,
    SafePythonSandbox, SandboxResult, VerificationLoopController, toy_generator,
)


@pytest.fixture
def sandbox():
    if not phase._supported_platform():
        pytest.skip("native Linux x86-64 sandbox qualification required")
    # Do not silently skip if seccomp is unavailable on a purported target.
    box = SafePythonSandbox()
    assert box.run(b"print(1)").status == "ok", "isolation setup is mandatory"
    return box


def test_allowlisted_computation(sandbox):
    code = b"import math\ndef f(n):\n    return sum(i*i for i in range(n))\nprint(f(5), math.gcd(12, 18))"
    result = sandbox.run(code)
    assert result.status == "ok"
    assert result.output == b"30 6\n"


@pytest.mark.parametrize("code", [
    b"import os", b"import subprocess", b"import socket", b"import pathlib",
    b"import urllib.request", b"from math import sqrt", b"import math as m",
    b"__import__('os')", b"getattr(1, '__class__')", b"(1).__class__",
    b"eval('1+1')", b"exec('print(1)')", b"import math\nmath.__dict__",
    b"class X: pass", b"while True: pass", b"print(1)\nwhile 1: pass",
    b"import math\nmath.sqrt = print", b"math = 2", b"print = 1",
])
def test_policy_rejects_before_execution(sandbox, code):
    result = sandbox.run(code)
    assert result.status == "rejected"
    assert b"_PolicyError:" in result.output
    assert not result.output.startswith(b"1\n")
    assert result.elapsed_s < 2.0


def test_file_write_and_read_blocked(sandbox, tmp_path):
    target = tmp_path / "must-not-exist.txt"
    secret = tmp_path / "read-not-allowed.txt"
    secret.write_bytes(b"private fixture")
    for text in (f"open({str(target)!r}, 'w').write('bad')",
                 f"open({str(secret)!r}).read()"):
        result = sandbox.run(text.encode())
        assert result.status == "rejected"
        assert b"private fixture" not in result.output
    assert not target.exists()
    assert secret.read_bytes() == b"private fixture"


@pytest.mark.parametrize("operation", ["write", "read", "socket", "fork", "exec", "mmap_exec"])
def test_kernel_denies_even_without_ast(sandbox, tmp_path, operation):
    """Trusted qualification probe deliberately bypasses the AST layer.

    Never expose this entrypoint or its commands through the model adapter.
    SIGSYS proves kernel enforcement rather than a NameError from Python.
    """
    target = tmp_path / "kernel-write-must-not-exist"
    readable = tmp_path / "kernel-read-fixture"
    readable.write_text("fixture")
    probe = f"""
import sys, os, socket, mmap
sys.path.insert(0, {str(Path(phase.__file__).resolve().parent)!r})
from sandbox_verification_loop import _install_linux_filter
_install_linux_filter()
{ {
    'write': f'os.open({str(target)!r}, os.O_CREAT | os.O_WRONLY, 0o600)',
    'read': f'os.open({str(readable)!r}, os.O_RDONLY)',
    'socket': 'socket.socket(socket.AF_INET, socket.SOCK_STREAM)',
    'fork': 'os.fork()',
    'exec': "os.execv('/bin/true', ['/bin/true'])",
    'mmap_exec': 'mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_EXEC)',
}[operation] }
os._exit(99)
"""
    # Suppress probe core dumps before intentionally provoking SIGSYS.
    probe = "import resource\nresource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n" + probe
    proc = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", probe],
                          capture_output=True, timeout=2.0, check=False)
    assert proc.returncode == -signal.SIGSYS, (operation, proc.returncode, proc.stderr)
    assert not target.exists()


def test_wall_timeout_and_reap(sandbox):
    # A finite but practically unbounded operation passes AST checks; the parent
    # wall clock (not just a static while ban) must terminate it.
    start = time.monotonic()
    result = SafePythonSandbox(timeout_s=0.25).run(b"print('started')\nsum(range(10**12))")
    elapsed = time.monotonic() - start
    assert result.status == "timeout"
    assert elapsed < 2.0  # hard upper target on this qualified host
    assert result.elapsed_s <= elapsed
    assert sandbox.run(b"print(9)").output == b"9\n"  # fresh process still works


def test_cpu_limit(sandbox):
    result = sandbox.run(b"sum(range(10**12))")
    assert result.status == "resource_limit"
    assert result.elapsed_s < 2.0


def test_memory_cap(sandbox):
    result = sandbox.run(b"x = 'a' * (256 * 1024 * 1024)\nprint(len(x))")
    assert result.status == "resource_limit"
    assert b"MemoryError" in result.output
    assert result.elapsed_s < 2.0


def test_output_cap_and_utf8_boundary(sandbox):
    result = sandbox.run("print('雪' * 3000)".encode())
    assert result.status == "output_limit"
    assert len(result.output) == 2046 <= MAX_OUTPUT
    assert result.output.decode() == "雪" * 682
    exact = sandbox.run(b"print('a' * 2048, end='')")
    assert exact.status == "ok" and len(exact.output) == MAX_OUTPUT
    overflow = sandbox.run(b"print('a' * 2048)")
    assert overflow.status == "output_limit" and len(overflow.output) == MAX_OUTPUT


def test_source_limit_and_invalid_utf8(sandbox):
    assert sandbox.run(b" " * (MAX_SOURCE + 1)).status == "rejected"
    assert sandbox.run(b"\xff").status == "rejected"


def test_fresh_process_state(sandbox):
    assert sandbox.run(b"x = 12").status == "ok"
    result = sandbox.run(b"print(x)")
    assert result.status == "error" and b"NameError" in result.output


def test_unsupported_platform_fails_closed(monkeypatch):
    monkeypatch.setattr(phase, "_supported_platform", lambda: False)
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported platform attempted to launch a worker")
    monkeypatch.setattr(phase.subprocess, "Popen", forbidden)
    assert SafePythonSandbox().run(b"print(1)").status == "isolation_unavailable"


class RecordingSandbox:
    def __init__(self, result=None):
        self.sources = []
        self.result = result or SandboxResult("ok", b"42\n", 0.0)

    def run(self, source):
        self.sources.append(source)
        return self.result


@pytest.mark.parametrize("score, explicit, count", [(0.49, False, 0), (0.5, False, 1),
                                                     (0.0, True, 1), (1.0, True, 1)])
def test_trigger_threshold_or_explicit(score, explicit, count):
    box = RecordingSandbox()
    draft = b"<check>print(42)</check>" if explicit else b"print(42)"
    result = VerificationLoopController(box, tau=0.5, max_rounds=1).run(
        b"P", lambda p: draft, lambda p: score)
    assert len(box.sources) == count
    assert result.generation_calls == count + 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_score_fails_before_execution(bad):
    box = RecordingSandbox()
    with pytest.raises(ValueError):
        VerificationLoopController(box).run(b"P", lambda p: b"print(1)", lambda p: bad)
    assert box.sources == []


@pytest.mark.parametrize("mode, expected", [("single", 0), ("always", 1), ("uncertainty", 0)])
def test_arm_modes(mode, expected):
    box = RecordingSandbox()
    def gen(p):
        return b"<final>42</final>" if RESULT_CLOSE in p else b"print(42)"
    result = VerificationLoopController(box).run(b"P", gen, lambda p: 0.01, mode=mode)
    assert len(box.sources) == expected
    assert result.generation_calls == expected + 1


def test_always_on_does_not_bypass_initial_execution_on_final_marker():
    box = RecordingSandbox()
    result = VerificationLoopController(box, max_rounds=1).run(
        b"P", lambda p: b"<final>42</final>", mode="always")
    assert result.events[0].result.status == "protocol_error"
    assert result.stop_reason == "round_limit"
    assert box.sources == []


@pytest.mark.parametrize("draft", [b"<check>print(1)", b"</check><check>",
                                  b"<check></check>", b"<check>x</check><check>y</check>"])
def test_malformed_check_never_executes(draft):
    box = RecordingSandbox()
    result = VerificationLoopController(box, max_rounds=1).run(b"P", lambda p: draft, lambda p: 0)
    assert box.sources == []
    assert result.events[0].result.status == "protocol_error"
    assert result.stop_reason == "round_limit"


def test_round_limit_and_no_false_verification():
    box = RecordingSandbox(SandboxResult("error", b"Traceback\nNameError\n", 0.0))
    result = VerificationLoopController(box).run(b"P", lambda p: b"<check>missing</check>", lambda p: 1)
    assert len(box.sources) == len(result.events) == 3
    assert result.generation_calls == 4
    assert result.stop_reason == "round_limit"
    assert result.final_answer_verified is False
    assert [event.round for event in result.events] == [1, 2, 3]


def test_zero_rounds_and_context_cap():
    box = RecordingSandbox()
    assert VerificationLoopController(box, max_rounds=0).run(
        b"P", lambda p: b"<check>1</check>", lambda p: 1).stop_reason == "round_limit"
    capped = VerificationLoopController(box, context_limit_bytes=64).run(
        b"P", lambda p: b"<check>1</check>", lambda p: 1)
    assert capped.stop_reason == "context_limit" and box.sources == []
    assert len(capped.context) <= 64
    oversized = VerificationLoopController(box, context_limit_bytes=4).run(
        b"P", lambda p: b"12345", lambda p: 1)
    assert oversized.context == b"P" and oversized.answer == b""


def test_isolation_failure_stops_without_revision():
    box = RecordingSandbox(SandboxResult("isolation_unavailable", b"", 0.0))
    result = VerificationLoopController(box).run(b"P", lambda p: b"<check>1</check>", lambda p: 1)
    assert result.stop_reason == "sandbox_failed_closed"
    assert result.generation_calls == 1
    assert b"<result>SandboxError: isolation_unavailable\n</result>" in result.context
    assert result.final_answer_verified is False


def test_exact_utf8_round_trip(sandbox):
    prompt = "任务 — café 🧪\n".encode()
    draft = "<check>print('é雪🙂', end='')</check>".encode()
    seen = []
    def generate(prefix):
        seen.append(prefix)
        return draft if len(seen) == 1 else "<final>正确</final>".encode()
    result = VerificationLoopController(sandbox).run(prompt, generate, lambda p: 0)
    payload = "é雪🙂".encode()
    frame = RESULT_OPEN + payload + RESULT_CLOSE
    assert seen == [prompt, prompt + draft + frame]
    assert result.events[0].result.output == payload
    event = result.events[0]
    assert result.context[event.frame_start:event.frame_end] == frame
    assert result.answer == "正确".encode()
    assert result.context.decode().encode() == result.context


def test_delimiter_like_stdout_is_data_not_recursive_execution(sandbox):
    # Construct a reserved tag at runtime without embedding a check delimiter in source.
    draft = b"<check>print('<' + '/result>' + '<' + 'check>')</check>"
    calls = []
    def gen(prefix):
        calls.append(prefix)
        return draft if len(calls) == 1 else b"<final>done</final>"
    result = VerificationLoopController(sandbox).run(b"P", gen, lambda p: 0)
    assert len(result.events) == 1
    assert result.events[0].result.output == b"</result><check>\n"
    assert result.answer == b"done"
    assert result.context.count(RESULT_OPEN) == 1


def test_real_multiround_fix_after_tracebacks(sandbox):
    seen = []
    def gen(prefix):
        seen.append(prefix)
        return toy_generator(prefix)
    result = VerificationLoopController(sandbox).run(b"Compute six times seven.\n", gen,
        lambda p: 0.1 if p.endswith(b"</final>") else 0.9)
    assert [e.result.status for e in result.events] == ["error", "error", "ok"]
    assert b"ZeroDivisionError" in seen[1] and b"NameError" not in seen[1]
    assert b"NameError" in seen[2] and b"<result>42\n</result>" not in seen[2]
    assert seen[3].endswith(b"<result>42\n</result>")
    assert result.answer == b"42" and result.generation_calls == 4
    assert all(b.startswith(a) for a, b in zip(seen, seen[1:]))
    assert result.final_answer_verified is False


def test_causal_prefix_independent_of_future_tool_outcome():
    """Exact orchestration prefix equality; not a native transformer logit test."""
    traces = []
    for future in (b"left\n", b"right\n"):
        seen, scores = [], []
        def gen(prefix):
            seen.append(prefix)
            return b"<check>print(1)</check>" if len(seen) == 1 else b"<final>done</final>"
        def score(prefix):
            scores.append(prefix)
            return 0.0
        box = RecordingSandbox(SandboxResult("ok", future, 0.0))
        result = VerificationLoopController(box).run(b"P", gen, score)
        traces.append((seen, scores, result))
    assert traces[0][0][0] == traces[1][0][0] == b"P"
    assert traces[0][1][0] == traces[1][1][0] == b"P<check>print(1)</check>"
    assert traces[0][0][1] != traces[1][0][1]
    for seen, scores, result in traces:
        assert seen[1].startswith(scores[0]) and result.context.startswith(seen[1])
        assert len(result.events) == 1


class ToyTorchGenerator(torch.nn.Module):
    """Fixture with existing parameters and fixed preallocated KV-shaped storage.

    No native NexusExpanse cache behavior is asserted by this toy test.
    """
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(256, dtype=torch.float32))
        self.register_buffer("kv", torch.zeros(2, 1, 16, 4))
        self.donor_forward_calls = 0

    def forward(self, prefix):
        # Use existing byte IDs, no tokenizer, no parameter or cache allocation.
        # The deterministic toy correction policy is deliberately not learned.
        with torch.no_grad():
            if prefix:
                assert int(self.weight[prefix[-1]].item()) == prefix[-1]
        return toy_generator(prefix)


def test_zero_added_parameters_kv_and_weight_modification(sandbox):
    model = ToyTorchGenerator().eval()
    weights_before = {k: v.detach().clone() for k, v in model.named_parameters()}
    state_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    param_count = sum(p.numel() for p in model.parameters())
    ptrs = {k: v.data_ptr() for k, v in model.named_parameters()}
    kv_ptr = model.kv.data_ptr()
    kv_bytes = model.kv.untyped_storage().nbytes()
    controller = VerificationLoopController(sandbox)
    result = controller.run(b"P", model, lambda p: 0.0)
    assert result.answer == b"42"
    assert sum(p.numel() for p in model.parameters()) - param_count == 0
    assert model.kv.untyped_storage().nbytes() - kv_bytes == 0
    assert model.kv.data_ptr() == kv_ptr
    assert set(model.state_dict()) == set(state_before)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in state_before.items())
    assert all(torch.equal(p, weights_before[k]) and p.data_ptr() == ptrs[k]
               for k, p in model.named_parameters())
    assert max((p - weights_before[k]).abs().max().item() for k, p in model.named_parameters()) == 0.0
    assert model.donor_forward_calls == 0
    assert not isinstance(controller, torch.nn.Module)


@pytest.mark.parametrize("kwargs", [{"timeout_s": 2.01}, {"timeout_s": 0}, {"timeout_s": math.nan}])
def test_timeout_config_cannot_exceed_cap(kwargs):
    with pytest.raises(ValueError):
        SafePythonSandbox(**kwargs)


@pytest.mark.parametrize("kwargs", [{"max_rounds": 4}, {"max_rounds": -1}, {"tau": math.nan},
                                     {"context_limit_bytes": 0}])
def test_controller_config_rejected(kwargs):
    with pytest.raises(ValueError):
        VerificationLoopController(**kwargs)


def test_partial_failure_status_does_not_modify_output():
    box = RecordingSandbox(SandboxResult("timeout", b"partial\n", 0.25))
    seen = []
    def gen(prefix):
        seen.append(prefix)
        return b"<check>print(1)</check>" if len(seen) == 1 else b"<final>unknown</final>"
    result = VerificationLoopController(box).run(b"P", gen, lambda p: 0.0)
    assert seen[1].endswith(b"<status>timeout</status><result>partial\n</result>")
    event = result.events[0]
    assert result.context[event.frame_start:event.frame_end] == b"<result>partial\n</result>"
    assert event.result.output == b"partial\n"
    assert result.final_answer_verified is False
