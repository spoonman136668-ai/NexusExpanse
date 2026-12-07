"""Fail-closed bounded verification. No model or snapshot changes."""
from dataclasses import dataclass
from pathlib import Path
import platform
import re
import subprocess
import sys
import time


@dataclass(frozen=True)
class SandboxResult:
    passed: bool
    output: bytes
    reason: str


class SafePythonSandbox:
    def __init__(self, *, timeout=2.0):
        if not 0 < timeout <= 2.0:
            raise ValueError('timeout must be in (0, 2] seconds')
        self.timeout = timeout

    def run(self, source):
        if type(source) is not str or len(source.encode('utf-8')) > 16384:
            return SandboxResult(False, b'', 'source_limit')
        if sys.platform != 'linux' or platform.machine() != 'x86_64':
            return SandboxResult(False, b'', 'unsupported_platform')
        start = time.monotonic()
        try:
            result = subprocess.run(
                [sys.executable, '-I', '-S', str(Path(__file__).with_name('safe_python_worker.py'))],
                input=source.encode('utf-8'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=self.timeout, close_fds=True, env={'PYTHONHASHSEED': '0'},
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(False, b'', 'timeout')
        except OSError:
            return SandboxResult(False, b'', 'unavailable')
        if len(result.stdout) > 2048 or time.monotonic() - start > self.timeout:
            return SandboxResult(False, b'', 'resource_limit')
        return SandboxResult(result.returncode == 0, result.stdout,
                             'ok' if result.returncode == 0 else 'rejected')


class VerificationLoopController:
    """A revision callback receives raw bytes including escaped verifier feedback."""
    def __init__(self, sandbox=None, *, max_rounds=3):
        if type(max_rounds) is not int or not 1 <= max_rounds <= 3:
            raise ValueError('max_rounds must be in 1..3')
        self.sandbox = sandbox or SafePythonSandbox()
        self.max_rounds = max_rounds

    def run(self, candidate, revise):
        if type(candidate) is not bytes:
            raise ValueError('candidate must be raw bytes')
        history = []
        for _ in range(self.max_rounds):
            checks = re.findall(rb'<check>(.*?)</check>', candidate, flags=re.DOTALL)
            if len(checks) != 1:
                return candidate, history  # Plain text is never executed.
            try:
                result = self.sandbox.run(checks[0].decode('utf-8', errors='strict'))
            except UnicodeError:
                result = SandboxResult(False, b'', 'invalid_utf8')
            history.append(result)
            # Hex encoding prevents output from injecting protocol delimiters.
            feedback = b'<result>' + (b'PASS:' if result.passed else b'FAIL:') + result.output.hex().encode() + b'</result>'
            candidate += feedback
            if result.passed or len(history) == self.max_rounds:
                break
            candidate = revise(candidate)
            if type(candidate) is not bytes:
                raise ValueError('revision must be raw bytes')
        return candidate, history
