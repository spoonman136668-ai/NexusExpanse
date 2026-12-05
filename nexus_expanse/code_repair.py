"""Bounded Python feedback using the task prompt and candidate bytes."""

import ast
from dataclasses import dataclass, replace
from functools import cached_property

from nexus_expanse.python_fn_sandbox import MISMATCH, REJECTED, run_function
from nexus_expanse.structured_verifiers import THINK_CLOSE, THINK_OPEN
from nexus_expanse.verified_search import (
    MAX_OUTPUT, MAX_PROMPT, SIGNATURE, SearchResult, Verification,
    _function, _function_case_value, function_sources, make_verifier,
)

MAX_PUBLIC_CASES = 8
MAX_EXAMPLE_LINE = 256
MAX_CODE_REPAIRS = 4


def prompt_header(prompt):
    if type(prompt) is not bytes or not 1 <= len(prompt) <= MAX_PROMPT:
        raise ValueError("expected a bounded raw-byte Python prompt")
    text = prompt.decode("ascii", errors="replace")
    last = SIGNATURE.search(text)
    if last:
        signature, _ = _function(last[1] + "\n    return None")
    else:
        try:
            tree = ast.parse(text)
        except (SyntaxError, RecursionError) as exc:
            raise ValueError("expected a plain Python task signature") from exc
        functions = [node for node in tree.body if type(node) is ast.FunctionDef]
        if len(functions) != 1:
            raise ValueError("expected one Python task signature")
        fn = functions[0]
        args = fn.args
        if (fn.decorator_list or args.defaults or args.kwonlyargs or args.posonlyargs
                or args.vararg or args.kwarg or getattr(fn, "type_params", ()) or len(args.args) > 8):
            raise ValueError("unsupported Python task signature")
        signature = fn.name, tuple(arg.arg for arg in args.args)
    name, args = signature
    return f"def {name}({', '.join(args)}):", signature


def _example_line(line):
    return line.strip().removeprefix("#").strip()


def public_doctests(prompt, signature):
    """Extract only bounded, positional calls to the supplied function."""
    name, args = signature
    lines = prompt.decode("ascii", errors="replace").splitlines()
    cases = []
    for first, second in zip(lines, lines[1:]):
        first, second = _example_line(first), _example_line(second)
        if not first.startswith(">>> ") or max(len(first), len(second)) > MAX_EXAMPLE_LINE or not second:
            continue
        try:
            call = ast.parse(first[4:], mode="eval").body
            if (type(call) is not ast.Call or type(call.func) is not ast.Name
                    or call.func.id != name or len(call.args) != len(args) or call.keywords):
                continue
            inputs = [_function_case_value(ast.literal_eval(value)) for value in call.args]
            expected = _function_case_value(ast.literal_eval(second))
        except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError):
            continue
        cases.append((inputs, expected))
        if len(cases) == MAX_PUBLIC_CASES:
            break
    return tuple(cases)


def _implementation(raw, allow_think):
    if allow_think and raw.lstrip().startswith(THINK_OPEN):
        _, close, answer = raw.lstrip()[len(THINK_OPEN):].partition(THINK_CLOSE)
        return answer if close else b""
    return raw


@dataclass(frozen=True)
class PublicPython:
    prompt: bytes
    allow_think: bool = False

    @cached_property
    def signature(self):
        return prompt_header(self.prompt)

    @cached_property
    def verifier_prompt(self):
        text = self.prompt.decode("ascii", errors="replace")
        match = SIGNATURE.search(text)
        continuation = text[match.end(1):] if match else "\n"
        return self.signature[0] + continuation

    @cached_property
    def cases(self):
        return public_doctests(self.prompt, self.signature[1])

    def __call__(self, raw):
        total = len(self.cases)
        raw = _implementation(raw, self.allow_think)
        if raw is None or not 1 <= len(raw) <= MAX_OUTPUT:
            return Verification(False, 0, total, REJECTED)
        try:
            code = raw.decode("ascii")
        except UnicodeError:
            return Verification(False, 0, total, REJECTED)
        header, signature = self.signature
        source, alternative = function_sources(code, header, self.verifier_prompt[len(header):])
        passed, error = run_function(source, alternative, signature, self.cases, require_valid_syntax=True)
        return Verification(error is None and passed == total, passed, total, error)

    def bind_hidden(self, load_tests):
        """Defer loading and binding hidden cases until the selected bytes are fixed."""
        def verify(raw):
            return make_verifier("python_fn", self.verifier_prompt.encode(), load_tests())(
                _implementation(raw, self.allow_think))
        return verify


def diagnostic_prompt(prompt, result):
    if result.error == REJECTED:
        label = "invalid sandbox syntax"
    elif result.error in ("Python instruction budget exhausted", "Python sandbox timed out"):
        label = "execution limit"
    elif result.error == MISMATCH:
        label = "public doctest mismatch"
    else:
        label = "bounded execution error"
    return prompt + f"\n# Previous attempt failed ({label}); corrected implementation:\n".encode("ascii")


def select_and_repair(engine, prompt, public, *, candidates, max_bytes, stop_bytes, seed,
                      temperature, top_p, max_code_repairs, waves=None):
    if type(max_code_repairs) is not int or not 0 <= max_code_repairs <= MAX_CODE_REPAIRS:
        raise ValueError(f"max_code_repairs must be in 0..{MAX_CODE_REPAIRS}")
    from nexus_expanse.verified_search import VerifiedByteSearch, merged_branching

    if isinstance(engine, VerifiedByteSearch):
        engine = engine.for_prompt(prompt)

    pool, rollouts = [], []
    donor_calls = 0
    for end in waves or (candidates,):
        # Use the same serial lane offsets for full-budget and staged replay.
        result = engine.run(prompt, public, candidates=end - len(pool), max_bytes=max_bytes,
                            stop_bytes=stop_bytes, seed=seed, temperature=temperature, top_p=top_p,
                            allow_think=public.allow_think, preserve_leading_indent=True,
                            candidate_offset=len(pool))
        rollouts.append(result)
        donor_calls += result.donor_forward_calls
        pool.extend(result.candidates)
        if any(candidate.verification.passed for candidate in pool):
            break
    index = _pick(pool)
    remaining = max_bytes - len(pool[index].raw)
    repairs = 0
    while remaining > 0 and repairs < max_code_repairs and not pool[index].verification.passed:
        # Only an allowlisted diagnostic category enters the model prompt.
        amended = diagnostic_prompt(prompt, pool[-1 if repairs else index].verification)
        if len(amended) > MAX_PROMPT:
            break
        result = engine.run(amended, public, candidates=1, max_bytes=remaining, stop_bytes=stop_bytes,
                            seed=seed, temperature=0, top_p=1, allow_think=public.allow_think,
                            preserve_leading_indent=True)
        rollouts.append(result)
        donor_calls += result.donor_forward_calls
        candidate = result.selected
        remaining -= len(candidate.raw)
        pool.append(candidate)
        index = _pick(pool)
        repairs += 1
    return SearchResult(tuple(pool), donor_calls,
                        dict(selected_index=index, code_repairs_applied=repairs,
                             public_doctests_checked=len(public.cases),
                             public_passed=pool[index].verification.passed), merged_branching(rollouts))


def _pick(pool):
    def rank(index):
        candidate = pool[index]
        checked = candidate.verification
        executable = checked.error in (None, MISMATCH)
        return checked.passed, executable, candidate.logprob

    return max(range(len(pool)), key=rank)


def grade_selected(result, verify):
    candidates = [replace(item, verification=Verification(False, 0, 0, None))
                  for item in result.candidates]
    index = result.process["selected_index"]
    candidate = result.selected
    checked = (verify(candidate.raw) if candidate.verification.passed else
               Verification(False, 0, 0, candidate.verification.error))
    candidates[index] = replace(candidate, verification=checked)
    return replace(result, candidates=tuple(candidates))


def run(engine, prompt, verify, *, allow_think=False, **options):
    public = PublicPython(prompt, allow_think)
    result = select_and_repair(engine, prompt, public, **options)
    return grade_selected(result, verify)
