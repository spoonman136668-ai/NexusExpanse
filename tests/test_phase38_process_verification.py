"""Regression checks for bounded functions and reference-blind arithmetic voting."""

import json
import math
import os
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


def test_python_function_windows_startup_headroom_and_worker_deadline():
    expected_timeout = python_fn_sandbox.WINDOWS_TIMEOUT if os.name == "nt" else python_fn_sandbox.EXEC_TIMEOUT
    assert python_fn_sandbox.EXEC_TIMEOUT == 1.0
    assert python_fn_sandbox.TIMEOUT == expected_timeout
    request = dict(source="def f(x):\n    return x\n", alternative=None, signature=("f", ["x"]), cases=[([0], 0)])
    assert python_fn_sandbox._worker(request, exec_timeout=-1.0) == (0, "Python sandbox timed out")
    verify_loop = make_verifier("python_fn", b"def f(x):\n    ", [dict(args=[0], expected=0)])
    assert verify_loop(b"while True:\n        x += 1\n    return x") == (False, 0, 1, "Python instruction budget exhausted")
    verify_he = make_verifier("python_fn", b"def get_positive(l):\n    ",
                              [dict(args=[[-1, 2, -4, 5, 6]], expected=[2, 5, 6])])
    body = b'"""Return positives."""\n    out = []\n    for num in l:\n        if num > 0:\n            out.append(num)\n    return out\n'
    assert verify_he(body) == (True, 1, 1, None)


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
    (b"26 + 26 = 48\n52", 0, 1, "52"),
    (b"<think>4*2=8=5</think>\n5", 1, 1, "5"),
    (b"x" * 513, 0, 0, None),
])
def test_candidate_equations_are_scored(raw, correct, incorrect, answer):
    assert process_verifier.inspect_candidate(raw) == dict(correct_equations=correct, false_equations=incorrect,
                                                            answer=answer)


@pytest.mark.parametrize(("reasoning", "correct", "incorrect"), [
    ("<<26*12=38>> and <<38*8=264>> and $<<38+64=156>>", 0, 3),
    ("<<26*12=312>>", 1, 0),
    ("16 + 12 = 24, 24/2 = 12 and 30*1/3 = 10, while 70*1/3 = 10", 2, 2),
    ("4 + 7 = 13. Then $26 x 12 = $38.", 0, 2),
    (r"$4872 - 4872 = \boxed{1468}$", 0, 1),
    (r"$\frac{350}{350} = \boxed{85}$", 0, 1),
    (r"$3 \cdot 7 = \boxed{19}$ and $3 \times 7 = \boxed{21}$", 1, 1),
    (r"x = 20, r = \frac{1}{2}, a^2 + b^2 = c^2, a^2 + 2 = 3, and x + 2 = 3", 0, 0),
    ("x-2 = 4; ab + 2 = 3; 2+4 = 2 x; 26x 12 = 38; 26 x12 = 38; 26x12 = 38", 0, 0),
    ("We compute -2 + 5 = 3. Then 26 x 12 = 312.", 2, 0),
    ("We compute <<26*12=312>> and confirm that 26 * 12 = 312.", 1, 0),
    ("<think>26 + 26 = 52</think>Then 16 + 12 = 24.", 1, 1),
])
def test_live_arithmetic_formats(reasoning, correct, incorrect):
    scores = process_verifier.inspect_candidate((reasoning + "\nThe answer is: 12").encode())
    assert scores == dict(correct_equations=correct, false_equations=incorrect, answer="12")


@pytest.mark.parametrize(("completion", "answer"), [
    (r"The answer is: 99. " "\n" r"Therefore $\boxed{12}$.THE ANSWER IS: $12$. ", "12"),
    (r"The result is \boxed{44}." "\n#### 14\n#### 12\n", "12"),
    (r"Earlier \boxed{8}; so $\boxed{\frac{12}{24}}$. Done.", "1/2"),
    ("some reasoning\n\n $12$.\n", "12"),
])
def test_final_answer_marker_precedence(completion, answer):
    assert process_verifier.inspect_candidate(completion.encode())["answer"] == answer


def test_live_prose_answers_share_a_vote_bucket_and_grade_once():
    proposals = [
        (b"#### 12\nThe answer is: 12", -0.4),
        (rb"Therefore ... $\boxed{12}$.The answer is: 12", -0.5),
        (b"The answer is: 13", -0.1),
    ]
    pool = SearchResult(tuple(ByteCandidate(raw, logprob, ungraded_candidate(raw), 0.)
                              for raw, logprob in proposals), 0)
    calls = []

    def verify(raw):
        calls.append(raw)
        return Verification(raw == b"12", int(raw == b"12"), 1, None)

    result = grade_process(pool, verify, b"\n\n")
    assert result.selected.raw == proposals[0][0]
    assert calls == [b"12"]
    assert result.process["answers"] == pytest.approx({"12": math.exp(-0.3) + math.exp(-0.4), "13": 1.0})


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


def test_eval_ladder_accepts_answer_is_colon_prefix():
    from fractions import Fraction
    from nexus_expanse import eval_ladder

    assert eval_ladder._gsm_answer("Step 1: 4 + 4 = 8.\n#### 8\nThe answer is: 8") == Fraction(8)
    assert eval_ladder._gsm_answer("The answer is: $72.") == Fraction(72)
    assert eval_ladder._gsm_answer("The answer is = -5") == Fraction(-5)
    assert eval_ladder._gsm_answer("Answer is: 12") == Fraction(12)
    assert eval_ladder._normalized_math(r"The answer is: \frac{1}{2}") == Fraction(1, 2)
    assert eval_ladder.option_letter("The answer is: B", "ABCD") == "B"
    assert eval_ladder._gsm_answer("The answer is:") is None
