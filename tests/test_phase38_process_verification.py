"""Regression checks for bounded functions and reference-blind arithmetic voting."""

import json
import subprocess
import sys
import pytest

from nexus_expanse import process_verifier, python_fn_sandbox
from nexus_expanse.verified_search import (
    ByteCandidate, SearchResult, Verification, grade_process, make_verifier, ungraded_candidate,
)


def test_python_function_preserves_old_results_and_handles_body_indentation():
    verify = make_verifier("python_fn", b"def f(x):\n    ", [dict(args=[[1, 2, 3]], expected=4)])
    assert verify(b"return x[0] + x[2]") == (True, 1, 1, None)
    assert verify(b"return 0") == (False, 0, 1, None)
    assert verify(b"total = 0\n    for value in x:\n        if value % 2:\n            total += value\n    return total").passed
    assert verify(b"def f(x):\n    odd = [v for v in x if v % 2]\n    return sum(odd)").passed


def test_python_function_comprehensions_and_pure_methods():
    verify = make_verifier("python_fn", b"def f(x):", [dict(args=[[2, 2, 3]], expected={"0": 3, "1": 2})])
    source = b"values = sorted({v for v in x}, reverse=True)\nreturn {str(i): v for i, v in enumerate(values)}"
    assert verify(source).passed
    verify = make_verifier("python_fn", b"def f(x):", [dict(args=[[1, 2, 3]], expected=[3, 2])])
    assert verify(b"out = []\nfor v in x[:0:-1]:\n    out.append(v)\nreturn out").passed


def test_python_function_has_hard_wall_timeout(monkeypatch):
    monkeypatch.setattr(python_fn_sandbox, "TIMEOUT", 0.001)
    verify = make_verifier("python_fn", b"def f(x):", [dict(args=[0], expected=0)])
    assert verify(b"x = x + 0\nreturn x") == (False, 0, 1, "Python sandbox timed out")


def test_python_function_replays_string_set_iteration():
    words = ["jade", "ivory", "pearl", "amber", "silver"]
    expected = json.loads(subprocess.check_output(
        [sys.executable, "-P", "-S", "-c", "import json; print(json.dumps(list(set(" + repr(words) + "))))"],
        env={"PYTHONHASHSEED": "0"},
    ))
    verify = make_verifier("python_fn", b"def f(x):", [dict(args=[words], expected=expected)])
    assert all(verify(b"words = {s for s in x}\nreturn list(words)").passed for _ in range(4))


@pytest.mark.parametrize(("raw", "correct", "incorrect", "answer"), [
    (b"<think>26 + 26 = 52.\n70 x 2 = 140\n<<4*2=8>>\n1 / 3 + 1 / 6 = 0.5</think>\n\\boxed{52}",
     4, 0, "52"),
    (b"<think>- 26 + 26 = 48\n1 / 0 = 0</think>\n#### 52", 0, 2, "52"),
    (b"<think>26 + 26 = 52", 0, 0, None),
    (b"26 + 26 = 48\n52", 0, 0, "52"),
    (b"<think>4*2=8=5</think>\n5", 1, 1, "5"),
    (b"x" * 513, 0, 0, None),
])
def test_only_own_scratchpad_equations_are_scored(raw, correct, incorrect, answer):
    assert process_verifier.inspect_candidate(raw) == dict(correct_equations=correct, false_equations=incorrect,
                                                            answer=answer)


def test_reference_runs_once_after_weighted_vote():
    proposals = (
        (b"<think>26+26=48</think>\n48", -0.01),
        (b"<think>26+26=52</think>\n48", -0.3),
        (b"<think>26+26=52</think>\n52", -0.6),
        (b"<think>26+26=52</think>\n52.0", -0.7),
    )
    pool = SearchResult(tuple(ByteCandidate(raw, logprob, ungraded_candidate(raw), 0.) for raw, logprob in proposals), 0)
    for passes in (True, False):
        called = []

        def verifier(raw):
            called.append(raw)
            return Verification(passes, int(passes), 1, None)

        result = grade_process(pool, verifier, b"\n\n")
        assert called == [b"52"] and result.selected.raw == proposals[2][0]
        assert result.selected.verification.passed is passes
        assert result.process["eligible_indices"] == [1, 2, 3]
