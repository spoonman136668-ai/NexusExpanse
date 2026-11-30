"""Local, objective scoring over LiveBench-shaped task files."""

from contextlib import nullcontext
import csv
from dataclasses import dataclass
from fractions import Fraction
import json
import operator
from pathlib import Path
import random
import re
from statistics import mean
import time
from typing import Callable

from nexus_expanse.structured_verifiers import THINK_OPEN, ifeval_instructions, parse_table, strict_json
from nexus_expanse.verified_search import (
    MAX_OUTPUT, MAX_PROMPT, SearchResult, Verification, grade_process, make_verifier,
    scratchpad_verifier, ungraded_candidate,
)

VERIFIERS = {"math": "arithmetic", "coding": "python_fn", "reasoning": "logic_csp",
             "data_analysis": "table_format", "instruction_following": "instruction_constraints"}
CATEGORIES = tuple(VERIFIERS)
MAX_JSONL_LINE = 4 * 1024 * 1024
BUILTIN_SEED = 3501
SCRATCHPAD_MIN_BYTES = 160


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    prompt: bytes
    verify: Callable[[bytes], Verification]
    max_bytes: int
    stop: bytes
    mode: str


@dataclass(frozen=True)
class Suite:
    tasks: tuple[Task, ...]
    unsupported: tuple[dict, ...]


class UnsupportedTask(ValueError):
    pass


def _last_answer(text):
    line = text.strip().rsplit("\n", 1)[-1].strip()
    line = re.sub(r"^(?:final answer|answer):\s*", "", line, flags=re.I)
    boxed = re.fullmatch(r"\$?\\(?:boxed|fbox)\{((?:[^{}]|\{[^{}]*\})*)\}\$?", line)
    if boxed:
        inner = boxed[1].strip()
        wrapped_text = re.fullmatch(r"\\text\{([^{}]*)\}", inner)
        return wrapped_text[1].strip() if wrapped_text else inner
    return line


def _normalized_answer(text):
    return re.sub(r" *, *", ",", " ".join(text.casefold().split()))


def _competition_answer(text):
    text = _normalized_answer(text)
    choice = re.fullmatch(r"\(([a-z])\)|([a-z])\.", text)
    if choice:
        return choice[1] or choice[2]
    integer = r"[+-]?[0-9]+"
    fraction = re.fullmatch(rf"({integer})\s*/\s*({integer})", text)
    if fraction is None:
        fraction = re.fullmatch(rf"\\(?:frac|dfrac|tfrac)\s*\{{\s*({integer})\s*\}}\s*\{{\s*({integer})\s*\}}", text)
    if fraction:
        numerator, denominator = map(int, fraction.groups())
        return str(Fraction(numerator, denominator)) if denominator else ""
    if re.fullmatch(integer, text):
        return str(int(text))
    return text


def _zebra_answer(text):
    solution = re.search(r"<solution>([^<>]+)</solution>\s*\Z", text)
    if solution:
        return solution[1]
    line = _last_answer(text)
    bold = re.search(r"(?<!\*)(\*{2,3})([^*\n]+)\1[.!]?\Z", line)
    return bold[2].strip() if bold else line


def _reference(answer, *, formatted=False, normalize=lambda text: text, extract=_last_answer):
    if type(answer) not in (int, str):
        raise UnsupportedTask("no scalar exact reference")
    text = str(answer).rstrip("\r\n")
    if not text or "\n" in text or "\r" in text or len(text.encode("utf-8")) > MAX_OUTPUT:
        raise UnsupportedTask("reference is not a bounded single line")
    if not formatted:
        expected = text.encode("utf-8")

        def exact(raw):
            passed = raw.rstrip(b"\r\n") == expected
            return Verification(passed, int(passed), 1, None)

        return exact
    expected = normalize(extract(text))
    if not expected:
        raise UnsupportedTask("empty normalized reference")

    def verify(raw):
        if not 1 <= len(raw) <= MAX_OUTPUT:
            return Verification(False, 0, 1, "expected a bounded byte continuation")
        if raw.lstrip().startswith(THINK_OPEN):
            return Verification(False, 0, 1, "enable scratchpad extraction for a leading think block")
        try:
            candidate = raw.decode("utf-8")
        except UnicodeError:
            return Verification(False, 0, 1, "expected UTF-8 answer")
        passed = normalize(extract(candidate)) == expected
        return Verification(passed, int(passed), 1, None)

    return verify


def _table_reference(row, prompt, answer):
    if type(answer) is dict and set(answer) == {"format", "columns", "rows"}:
        return answer
    if (row.get("subtask") or row.get("task")) != "tablereformat" or type(answer) is not str:
        raise UnsupportedTask("no exact table reference")
    target = row.get("target_format")
    if target is None:
        match = re.search(r"(?:^Target Format: *|format to +)(csv|tsv|jsonl?|markdown)\b", prompt, re.M | re.I)
        target = match[1].lower() if match else None
    if target not in ("csv", "tsv", "json", "jsonl", "markdown"):
        raise UnsupportedTask("uncovered tablereformat target")
    try:
        columns, rows = parse_table(answer.rstrip("\r\n"), target)
    except (ValueError, csv.Error, RecursionError) as exc:
        raise UnsupportedTask("table reference does not match the local grammar") from exc
    return dict(format=target, columns=columns, rows=rows)


def _formatted_table(verify, raw):
    raw = re.sub(rb"^\s*(?:final answer|answer):\s*", b"", raw, flags=re.I)
    fence = re.fullmatch(rb"\s*```(?:csv|tsv|jsonl?|markdown)?[ \t]*\r?\n(.*?)\r?\n```\s*", raw, flags=re.S | re.I)
    return verify(fence[1] if fence else raw)


def _official(row, category, prompt, raw):
    kind = VERIFIERS[category]
    answer = row.get("ground_truth")
    task = row.get("subtask") or row.get("task") or ""
    official = row.get("livebench_release_date") is not None
    task_name = task.casefold() if type(task) is str else ""
    if category == "math":
        if task_name == "aime" or task_name.startswith("aime_"):
            if type(answer) not in (str, int) or not re.fullmatch(r"[0-9]{1,3}", str(answer).strip()):
                raise UnsupportedTask("AIME requires an integer reference from 0 to 999")
            return _reference(answer, formatted=True, normalize=_competition_answer), "final_reference"
        parent = row.get("task")
        family = parent.casefold() if type(parent) is str else ""
        competitions = {"amc", "math_comp", "olympiad", "amps_hard"}
        if task_name in competitions or task_name.startswith("amc_") or family in competitions:
            return _reference(answer, formatted=True, normalize=_competition_answer), "final_reference"
        if official:
            raise UnsupportedTask(f"uncovered math grading rule: {task or 'missing task'}")
        if type(answer) not in (str, int):
            return make_verifier(kind, raw), kind
        if raw.rstrip().endswith(b"="):
            try:
                check = make_verifier(kind, raw)
                if check(str(answer).encode()).passed:
                    return check, kind
            except ValueError:
                pass
        return _reference(answer), "exact_reference"
    if category == "coding":
        # Public examples and opaque private test payloads cannot certify a solution.
        cases = row.get("tests", answer)
        if type(cases) is str and cases.lstrip().startswith("["):
            cases = strict_json(cases)
        if type(cases) is not list or not cases:
            raise UnsupportedTask("coding requires complete bounded JSON argument/expected tests")
        return make_verifier(kind, raw, cases), kind
    if category == "reasoning":
        if task_name == "zebra_puzzle" or task_name.startswith("zebra_puzzle_"):
            return (_reference(answer, formatted=True, normalize=lambda text: _normalized_answer(text.replace("-", " ")),
                               extract=_zebra_answer), "final_reference")
        if task == "spatial":
            return _reference(answer, formatted=True), "final_reference"
        if task == "web_of_lies_v2":
            def verdicts(text):
                return ",".join(part.strip().lower() for part in text.split(","))
            expected = verdicts(str(answer)).split(",")
            if len(expected) != 3 or set(expected) - {"yes", "no", "unknown"}:
                raise UnsupportedTask("expected three yes/no/unknown reference values")
            return _reference(answer, formatted=True, normalize=verdicts), "final_reference"
        if type(answer) is dict and set(answer) == {"variables", "constraints"}:
            spec = answer
        elif type(answer) is dict and answer and not official:
            spec = dict(variables={k: [v] for k, v in answer.items()},
                        constraints=[dict(type="equals", left=k, value=v) for k, v in answer.items()])
        elif not official:
            return _reference(answer), "exact_reference"
        else:
            raise UnsupportedTask(f"uncovered reasoning grading rule: {task or 'missing task'}")
    elif category == "data_analysis":
        if task == "cta":
            def label(text):
                return re.sub(r"[^\w]", "", text.casefold())
            return _reference(answer, formatted=True, normalize=label), "final_reference"
        table = make_verifier(kind, raw, spec=_table_reference(row, prompt, answer))
        return lambda candidate: _formatted_table(table, candidate), kind
    else:
        if "instruction_id_list" in row or "kwargs" in row:
            check = ifeval_instructions(row.get("instruction_id_list"), row.get("kwargs"))
            return lambda candidate: Verification(*check(candidate)), "ifeval_constraints"
        spec = answer
    return make_verifier(kind, raw, spec=spec), kind


def _task(row, key, category, *, allow_think):
    declared = row.get("verifier")
    is_local = "verifier" in row or "spec" in row
    if category not in VERIFIERS:
        raise UnsupportedTask("category outside the five local graders")
    if "prompt" in row:
        prompt = row["prompt"]
    else:
        turns = row.get("turns")
        if type(turns) is not list or len(turns) != 1:
            raise UnsupportedTask("requires exactly one prompt turn")
        prompt = turns[0]
    if type(prompt) is not str or not 1 <= len(raw := prompt.encode("utf-8")) <= MAX_PROMPT:
        raise UnsupportedTask("prompt outside the local byte limit")
    if is_local:
        kind = VERIFIERS[category]
        if declared is not None and declared != kind:
            raise ValueError("verifier conflicts with category")
        verify, mode = make_verifier(kind, raw, row.get("tests"), spec=row.get("spec")), kind
    else:
        try:
            verify, mode = _official(row, category, prompt, raw)
        except UnsupportedTask:
            raise
        except (ValueError, RecursionError) as exc:
            raise UnsupportedTask(str(exc)) from exc
    max_bytes = row.get("max_bytes", MAX_OUTPUT)
    default_stop = "\n" if mode in ("arithmetic", "logic_csp", "exact_reference") else "\n\n"
    if mode == "ifeval_constraints" and "length_constraints:nth_paragraph_first_word" in row["instruction_id_list"]:
        default_stop = "\n\n\n"
    stop = row.get("stop_text", default_stop)
    if (type(max_bytes) is not int or not 1 <= max_bytes <= MAX_OUTPUT or type(stop) is not str
            or not 1 <= len(stop.encode("utf-8")) <= 16):
        raise ValueError("invalid search limits in task row")
    if allow_think:
        verify = scratchpad_verifier(verify)
        if category in ("math", "reasoning"):
            max_bytes = max(max_bytes, SCRATCHPAD_MIN_BYTES)
    return Task(key, category, raw, verify, max_bytes, stop.encode("utf-8"), mode)


def suite_from_rows(rows, *, allow_think=False):
    tasks, unsupported, seen = [], [], set()
    for n, row in enumerate(rows, 1):
        if type(row) is not dict:
            raise ValueError(f"row {n}: expected a task object")
        key = row.get("question_id", row.get("id"))
        if type(key) not in (str, int) or not 1 <= len(key := str(key)) <= 256 or key in seen:
            raise ValueError(f"row {n}: missing or duplicate question ID")
        seen.add(key)
        raw_category = row.get("category")
        if type(raw_category) is not str or not 1 <= len(raw_category) <= 128:
            raise ValueError(f"row {n}: missing category")
        category = raw_category.lower().strip().replace(" ", "_").replace("-", "_")
        try:
            tasks.append(_task(row, key, category, allow_think=allow_think))
        except UnsupportedTask as exc:
            task_meta = {field: row[field] for field in ("task", "subtask", "livebench_release_date")
                         if type(row.get(field)) is str}
            unsupported.append(dict(question_id=key, category=category, reason=str(exc), **task_meta))
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"row {n} ({key}): {exc}") from exc
    if not seen:
        raise ValueError("empty task suite")
    return Suite(tuple(tasks), tuple(unsupported))


def iter_jsonl(path):
    with Path(path).open("rb") as source:
        line_number = 0
        while raw := source.readline(MAX_JSONL_LINE + 1):
            line_number += 1
            if len(raw) > MAX_JSONL_LINE:
                raise ValueError(f"JSONL line {line_number} exceeds its byte limit")
            if raw.strip():
                try:
                    row = strict_json(raw)
                except (ValueError, RecursionError) as exc:
                    raise ValueError(f"invalid JSONL line {line_number}: {exc}") from exc
                if type(row) is not dict:
                    raise ValueError(f"JSONL line {line_number} must be an object")
                yield row


def load_tasks_jsonl(path, *, allow_think=False):
    return suite_from_rows(iter_jsonl(path), allow_think=allow_think)


def evaluate_budgets(engine, suite, budgets, *, seed=42, max_bytes=MAX_OUTPUT, temperature=0.7,
                     top_p=0.9, allow_think=False, router=None, process_verify=False, replay=None):
    """Score nested greedy/nucleus budgets on the same raw proposals."""
    started = time.perf_counter()
    maximum = max(budgets)
    if replay is not None and len(budgets) != 1:
        raise ValueError("search policy requires a single reported budget")
    outputs = []
    for i, task in enumerate(suite.tasks):
        process = process_verify and task.category == "math"
        options = {"allow_think": True} if allow_think or process else {}
        limit = max(task.max_bytes, SCRATCHPAD_MIN_BYTES) if process else task.max_bytes
        session = nullcontext((engine, None)) if router is None else router.session(task.prompt, (task.category,))
        with session as (active, routing):
            if replay is None:
                result = active.run(task.prompt, ungraded_candidate if process else task.verify,
                                    candidates=maximum, max_bytes=min(max_bytes, limit),
                                    stop_bytes=task.stop, seed=seed + 64*i, temperature=temperature, top_p=top_p,
                                    **options)
            else:
                result = replay.run(active, task.prompt, task.verify, candidates=maximum,
                                    max_bytes=min(max_bytes, limit), stop_bytes=task.stop, seed=seed + 64*i,
                                    temperature=temperature, top_p=top_p, allow_think=allow_think,
                                    process=process, math_task=task.category == "math", verifier_kind=task.mode)
        del active
        outputs.append((result, routing, process))
    scoreboards = {}
    for budget in budgets:
        counts = {c: dict(passed=0, total=0,
                          unsupported=sum(u["category"] == c for u in suite.unsupported)) for c in CATEGORIES}
        tasks, decoded, elapsed = [], 0, 0.0
        for task, (result, routing, process) in zip(suite.tasks, outputs, strict=True):
            raced = result.candidates[:budget] if replay is None else result.candidates
            ranked = SearchResult(raced, result.donor_forward_calls) if replay is None else result
            if process and replay is None:
                ranked = grade_process(ranked, task.verify, task.stop)
            selected = ranked.selected
            decoded += sum(len(c.raw) for c in raced)
            elapsed += sum(c.seconds for c in raced)
            group = counts[task.category]
            group["total"] += 1
            group["passed"] += selected.verification.passed
            tasks.append(dict(question_id=task.id, category=task.category, mode=task.mode,
                              selected_hex=selected.raw.hex(), logprob=selected.logprob,
                              **selected.verification._asdict()))
            if routing is not None:
                tasks[-1]["routing"] = routing
            if process:
                tasks[-1]["process_verification"] = ranked.process
        scores = {c: v["passed"] / v["total"] if v["total"] else None for c, v in counts.items()}
        populated = [v for v in scores.values() if v is not None]
        source = dict(snapshot_sha256=engine.snapshot_sha256) if router is None else router.source()
        scoreboards[budget] = dict(**scores, overall_score=mean(populated) if populated else None, counts=counts,
                                   graded_categories=len(populated), candidates=budget, tasks=tasks, decoded_bytes=decoded,
                                   candidate_seconds=elapsed,
                                   donor_forward_calls=sum(result.donor_forward_calls for result, _, _ in outputs),
                                   unsupported=list(suite.unsupported), **source)
    return scoreboards, time.perf_counter() - started


def dev_records(seed=BUILTIN_SEED):
    """Generate local FIT, calibration, and CHECK tasks with disjoint IDs/prompts."""
    rng = random.Random(seed)
    groups = {c: [] for c in CATEGORIES}

    def add(category, index, prompt, answer, limit, **extra):
        row = dict(question_id=f"{category}-{index}", category=category, verifier=VERIFIERS[category],
                   turns=[prompt], max_bytes=limit, **extra)
        groups[category].append((row, answer.encode("utf-8")))

    for glyph, op in (("+", operator.add), ("-", operator.sub), ("*", operator.mul), ("%", operator.mod)):
        for a in range(1, 13):
            for b in range(1, 9):
                if glyph in ("+", "*") and a > b:
                    continue
                lhs = f"{a}{glyph}{b}"
                add("math", lhs, lhs+"=", f"{op(a,b)}\n", 8)
    for k in range(1, 25):
        glyph, op, verb = ("+", operator.add, "Add") if k % 2 else ("*", operator.mul, "Multiply by")
        add("coding", k, f"# {verb} {k}.\ndef f(x):\n    ", f"return x{glyph}{k}\n\n", 24,
            tests=[dict(args=[x], expected=op(x,k)) for x in (-9,-3,0,2,7,13)])
        positions = [k, k+1]
        add("reasoning", k, f"Place A before B in distinct slots {k},{k+1}. Use A=n,B=n.\n", f"A={k},B={k+1}\n", 22,
            spec=dict(variables={"A":positions,"B":positions}, constraints=[dict(type="all_different",variables=["A","B"]),
                      dict(type="before",left="A",right="B")]))
        output = "csv" if k % 2 else "json"
        answer = f"id,value\n{k},{k+1}\n\n" if output == "csv" else json.dumps([{"id": k, "value": k+1}]) + "\n\n"
        add("data_analysis", k, f"Output {output} with headers id,value and record {k},{k+1}.\n", answer, 48,
            spec=dict(format=output, columns=["id","value"], rows=[[k,k+1]]))
        add("instruction_following", k, f"Write exactly two words, go then {k}.\n", f"go {k}\n\n", 16,
            spec=dict(min_words=2,max_words=2,exact_lines=1,must_start_with="go ",must_end_with=f" {k}"))
    fit, val, check = [], [], []
    for rows in groups.values():
        rng.shuffle(rows)
        check.extend(rows[:6]); val.extend(rows[6:8]); fit.extend(rows[8:])
    return fit, val, check


def builtin_dev_suite(*, allow_think=False):
    return suite_from_rows((row for row, _ in dev_records()[2]), allow_think=allow_think)
