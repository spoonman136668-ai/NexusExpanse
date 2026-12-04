"""Deterministic scoring for a unified, local evaluation pack."""

from contextlib import contextmanager, nullcontext
from functools import partial
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import re
from statistics import mean
import unicodedata

from nexus_expanse.agentic_eval import AGENT_SUITES, AgentTask, evaluate_task, make_task
from nexus_expanse.bounded_agent import ScriptedPolicy, SearchPolicy
from nexus_expanse.livebench_eval import Task, UnsupportedTask, iter_jsonl, suite_from_rows
from nexus_expanse.structured_verifiers import THINK_OPEN
from nexus_expanse.verified_search import (
    MAX_OUTPUT, MAX_PROMPT, Verification, grade_process, make_verifier, scratchpad_verifier, ungraded_candidate,
)

TIERS = {
    "tier1": ("gsm8k", "math500", "humaneval"),
    "tier2": ("livebench", "gpqa_diamond", "hle_diamond_text"),
}
SUITES = tuple(suite for group in TIERS.values() for suite in group)
DOMAIN_FAMILIES = {
    "gsm8k": "math",
    "math500": "math",
    "humaneval": "coding",
    "livebench": "general",
    "gpqa_diamond": "general",
    "hle_diamond_text": "general",
    "long_doc_qa": "general",
}
EXTENSION_SUITES = ("data_analytics_proxy", "gdpval_public")
CHOICES = "ABCD"
SEED = 42
SCHEMA = "nexus-eval-ladder-v1"
NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?"
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
ANSWER_PREFIX = re.compile(r"^(?:(?:final\s+)?answer\s*[:=]|(?:the\s+)?answer\s+is\b(?:\s*[:=])?)\s*", re.I)


@dataclass(frozen=True)
class LadderPack:
    tasks: tuple[tuple[str, Task], ...]
    unsupported: tuple[dict, ...]
    agent_tasks: tuple[AgentTask, ...] = ()


def _unwrap_math(text):
    text = text.strip()
    for opening, closing in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if text.startswith(opening) and text.endswith(closing) and len(text) > len(opening + closing):
            return text[len(opening):-len(closing)].strip()
    return text


def _final_line(text):
    return ANSWER_PREFIX.sub("", text.strip().rsplit("\n", 1)[-1].strip())


def _math_answer(text):
    text = _unwrap_math(_final_line(text))
    boxes = list(BOX.finditer(text))
    if boxes:
        box = boxes[-1]
        depth = 1
        for index in range(box.end(), len(text)):
            depth += (text[index] == "{") - (text[index] == "}")
            if not depth:
                if not text[index + 1:].strip(" \t$."):
                    return _unwrap_math(text[box.end():index])
                break
    return text


def _number(text):
    text = text.strip().replace("−", "-")
    if text.endswith(".") and not re.fullmatch(NUMBER, text):
        text = text[:-1].rstrip()
    if text.startswith("$"):
        text = text[1:].lstrip()
    ratio = re.fullmatch(rf"({NUMBER})\s*/\s*({NUMBER})", text)
    if ratio is None:
        ratio = re.fullmatch(rf"([+-]?)\\(?:dfrac|tfrac|frac)\s*\{{\s*({NUMBER})\s*\}}\s*\{{\s*({NUMBER})\s*\}}", text)
    if ratio:
        sign, numerator, denominator = ratio.groups() if len(ratio.groups()) == 3 else ("", *ratio.groups())
        upper, lower = (Fraction(Decimal(value.replace(",", ""))) for value in (numerator, denominator))
        return (-upper if sign == "-" else upper) / lower if lower else None
    percent = text.endswith(("%", r"\%"))
    if percent:
        text = text.rstrip("\\%").rstrip()
    if re.fullmatch(NUMBER, text):
        value = Fraction(Decimal(text.replace(",", "")))
        return value / 100 if percent else value
    return None


def _gsm_answer(text):
    line = text.strip().rsplit("\n", 1)[-1]
    return _number(_math_answer(line.removeprefix("####").strip()))


def _normalized_math(text):
    answer = _math_answer(text)
    number = _number(answer)
    if number is not None:
        return number
    answer = unicodedata.normalize("NFC", answer).replace("−", "-")
    answer = re.sub(r"\\(?:left|right)\b|\\[,!; ]", "", answer)
    answer = re.sub(r"\\[dt]frac\b", r"\\frac", answer)
    return "".join(answer.split()) or None


def option_letter(text, labels):
    line = _math_answer(text).strip().strip("*").strip()
    exact = re.fullmatch(rf"(?:\(([{labels}])\)|([{labels}]))[.!]?", line, re.I | re.ASCII)
    if exact:
        return (exact[1] or exact[2]).upper()
    labeled = re.fullmatch(rf"(?:\(([{labels}])\)|([{labels}])[.):])[ \t]+(.+)", line, re.I | re.ASCII)
    if labeled and not re.search(rf"(?:[,/]|\bor\b|\band\b)\s*\(?[{labels}]\b", labeled[3], re.I | re.ASCII):
        return (labeled[1] or labeled[2]).upper()
    return None


def _short_answer(text):
    answer = " ".join(unicodedata.normalize("NFKC", _math_answer(text)).casefold().split())
    if answer.endswith("."):
        answer = answer[:-1].rstrip()
    return answer or None


def _scalar_grader(answer, normalize):
    if type(answer) not in (str, int) or not 1 <= len(str(answer).encode("utf-8")) <= MAX_OUTPUT:
        raise UnsupportedTask("requires a bounded scalar reference")
    expected = normalize(str(answer))
    if expected is None:
        raise UnsupportedTask("reference does not match the grading rule")

    def verify(candidate):
        if not 1 <= len(candidate) <= MAX_OUTPUT or candidate.lstrip().startswith(THINK_OPEN):
            return Verification(False, 0, 1, "expected a bounded final answer")
        try:
            actual = normalize(candidate.decode("utf-8"))
        except UnicodeDecodeError:
            return Verification(False, 0, 1, "expected a UTF-8 answer")
        passed = actual == expected
        return Verification(passed, int(passed), 1, None)

    return verify


def _task(suite, key, row, *, allow_think, code_repair=False):
    if suite == "gdpval_public":
        raise UnsupportedTask("external_rubric requires an external grader")
    prompt = row.get("prompt")
    if type(prompt) is not str or not 1 <= len(raw := prompt.encode("utf-8")) <= MAX_PROMPT:
        raise UnsupportedTask("prompt outside the local byte limit")
    if suite == "data_analytics_proxy":
        from nexus_expanse.analytics_proxy import FIXTURES, prompt_for, verifier

        category = row.get("category")
        if type(category) is not str or category not in FIXTURES or prompt != prompt_for(category):
            raise UnsupportedTask("unknown local analytics fixture")
        mode = suite
        verify = verifier(category)
    elif suite == "humaneval":
        mode = "python_fn"
        try:
            if code_repair:
                from nexus_expanse.code_repair import PublicPython

                public = PublicPython(raw, allow_think)
                public.signature
                verify = public.bind_hidden(lambda: row.get("tests"))
            else:
                verify = make_verifier(mode, raw, row.get("tests"))
        except (ValueError, RecursionError) as exc:
            raise UnsupportedTask(str(exc)) from exc
    else:
        mode = "final_reference"
        if suite == "gsm8k":
            normalize = _gsm_answer
        elif suite == "math500":
            normalize = _normalized_math
        elif suite == "gpqa_diamond":
            normalize = lambda text: option_letter(text, CHOICES)
        else:
            answer_type = row.get("answer_type", "short_answer")
            if answer_type not in ("short_answer", "multiple_choice"):
                raise UnsupportedTask("uncovered HLE-Diamond answer type")
            labels = row.get("choice_labels", "ABCDEFGHIJ")
            if type(labels) is not str or not re.fullmatch(r"[A-Z]{2,26}", labels) or len(set(labels)) != len(labels):
                raise ValueError("invalid HLE-Diamond choice labels")
            normalize = (lambda text: option_letter(text, labels)) if answer_type == "multiple_choice" else _short_answer
        verify = _scalar_grader(row.get("answer"), normalize)
    limit = row.get("max_bytes", MAX_OUTPUT)
    stop = row.get("stop_text", "\n\n")
    if (type(limit) is not int or not 1 <= limit <= MAX_OUTPUT or type(stop) is not str
            or not 1 <= len(stop.encode("utf-8")) <= 16):
        raise ValueError("invalid search limits in task row")
    if allow_think and not (code_repair and suite == "humaneval"):
        verify = scratchpad_verifier(verify)
    return Task(key, row["category"] if suite == "data_analytics_proxy" else suite,
                raw, verify, limit, stop.encode("utf-8"), mode)


def pack_from_rows(rows, *, allow_think=False, code_repair=False):
    tasks, unsupported, agent_tasks, seen = [], [], [], set()
    for index, row in enumerate(rows, 1):
        suite = row.get("suite")
        key = row.get("id", row.get("question_id"))
        if suite not in (*SUITES, *AGENT_SUITES, *EXTENSION_SUITES) or type(key) not in (str, int) or not 1 <= len(key := str(key)) <= 256:
            raise ValueError(f"row {index}: expected a known suite and task ID")
        if (suite, key) in seen:
            raise ValueError(f"row {index}: duplicate {suite} task ID {key}")
        seen.add((suite, key))
        try:
            if suite in AGENT_SUITES:
                agent_tasks.append(make_task(row, key))
                continue
            outcome = None
            if suite == "livebench":
                existing = suite_from_rows([{**row, "question_id": key}], allow_think=allow_think)
                if existing.unsupported:
                    outcome, = existing.unsupported
                else:
                    task, = existing.tasks
            else:
                task = _task(suite, key, row, allow_think=allow_think, code_repair=code_repair)
            if outcome is None:
                tasks.append((suite, task))
            else:
                unsupported.append(dict(suite=suite, id=key, **outcome))
        except UnsupportedTask as exc:
            details = {"mode": "external_rubric"} if suite == "gdpval_public" else {}
            unsupported.append(dict(suite=suite, id=key, reason=str(exc), **details))
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"row {index} ({suite}/{key}): {exc}") from exc
    if not seen:
        raise ValueError("empty evaluation ladder pack")
    return LadderPack(tuple(tasks), tuple(unsupported), tuple(agent_tasks))


def load_pack(path, *, allow_think=False, code_repair=False):
    return pack_from_rows(iter_jsonl(path), allow_think=allow_think, code_repair=code_repair)


def _aggregate(groups):
    scores = [group["score"] for group in groups if group["score"] is not None]
    return dict(score=mean(scores) if scores else None,
                **{key: sum(group[key] for group in groups) for key in ("passed", "total", "unsupported")})


def _routing_labels(suite, category=None):
    exact = (suite,) if category is None else (category, suite)
    family = DOMAIN_FAMILIES.get(suite)
    return (*exact, family) if family is not None else exact


def evaluate(engine, pack, *, candidates, allow_think=False, agent_engine=None,
             agent_scripts=None, agent_monitor=False, tool_timeout=2.0, router=None, process_verify=False,
             replay=None, temperature=0.7, top_p=0.9, process_repair=False, max_repairs=2,
             code_repair=False, max_code_repairs=2, abstention=None, data_firewall=False):
    """Use the engine's verifier-first selection and report equally weighted suite scores."""
    tiers = {**TIERS, "tier3": AGENT_SUITES} if pack.agent_tasks else TIERS
    suites = (*SUITES, *AGENT_SUITES) if pack.agent_tasks else SUITES
    present = {suite for suite, _ in pack.tasks} | {item["suite"] for item in pack.unsupported}
    suites = (*suites, *(suite for suite in EXTENSION_SUITES if suite in present))
    counts = {suite: dict(passed=0, total=0, unsupported=0) for suite in suites}
    for item in pack.unsupported:
        counts[item["suite"]]["unsupported"] += 1
    tasks, decoded, donor_calls = [], 0, 0
    for index, (suite, task) in enumerate(pack.tasks):
        math_task = suite in ("gsm8k", "math500") or suite == "livebench" and task.category == "math"
        repair = process_repair and math_task
        process = (process_verify or repair) and math_task
        repair_options = dict(process_repair=True, max_repairs=max_repairs) if repair else {}
        code = code_repair and task.mode == "python_fn"
        code_options = dict(code_repair=True, max_code_repairs=max_code_repairs) if code else {}
        session = (nullcontext((engine, None)) if router is None
                   else router.session(task.prompt, _routing_labels(suite, task.category)))
        with session as (active, routing):
            if code and replay is None:
                from nexus_expanse.code_repair import run

                result = run(active, task.prompt, task.verify, candidates=candidates, max_bytes=task.max_bytes,
                             stop_bytes=task.stop, seed=SEED + 64 * index, temperature=temperature,
                             top_p=top_p, allow_think=allow_think, max_code_repairs=max_code_repairs)
            elif replay is None:
                result = active.run(task.prompt, ungraded_candidate if process and not repair else task.verify, candidates=candidates,
                                    max_bytes=task.max_bytes, stop_bytes=task.stop, seed=SEED + 64 * index,
                                    allow_think=allow_think or process, **repair_options)
            else:
                result = replay.run(active, task.prompt, task.verify, candidates=candidates,
                                    max_bytes=task.max_bytes, stop_bytes=task.stop, seed=SEED + 64 * index,
                                    temperature=temperature, top_p=top_p, allow_think=allow_think,
                                    process=process, math_task=math_task, verifier_kind=task.mode, **repair_options, **code_options)
            decision = {}
            if abstention is not None:
                from nexus_expanse.abstention import assess, canonical_answer, reference_blind_pool

                pool = reference_blind_pool(active, task.prompt, replay, result, candidates=candidates,
                                            max_bytes=task.max_bytes, stop_bytes=task.stop,
                                            seed=SEED + 64 * index, temperature=temperature,
                                            top_p=top_p, allow_think=allow_think or process)
                decision = assess(active, task.prompt, pool, abstention,
                                  partial(canonical_answer, math_task=math_task,
                                          allow_think=allow_think or process, code=task.mode.startswith("python"),
                                          numeric=suite == "gsm8k" or task.mode == "arithmetic"))
        del active
        if process and not repair and replay is None:
            result = grade_process(result, task.verify, task.stop)
        selected = result.selected
        branching = getattr(result, "branching", None)
        decoded += (sum(len(candidate.raw) for candidate in result.candidates) if branching is None
                    else branching["decoded_bytes"])
        donor_calls += result.donor_forward_calls
        counts[suite]["total"] += 1
        refused = decision.get("abstained", False)
        counts[suite]["passed"] += int(selected.verification.passed and not refused)
        # Include every proposal in a stable digest without bloating the scoreboard.
        proposals = [(candidate.raw.hex(), candidate.logprob.hex(), tuple(candidate.verification))
                     for candidate in result.candidates]
        proposal_sha = hashlib.sha256(json.dumps(proposals, separators=(",", ":")).encode()).hexdigest()
        tasks.append(dict(suite=suite, id=task.id, category=task.category, mode=task.mode,
                          selected_hex=selected.raw.hex(), greedy_hex=result.candidates[0].raw.hex(),
                          proposals_sha256=proposal_sha, **selected.verification._asdict()))
        if branching is not None:
            tasks[-1]["branching"] = branching
        if selected.inline is not None:
            tasks[-1].update(selected.inline)
        if data_firewall and selected.inline is not None:
            from nexus_expanse.data_firewall import candidate_events

            tasks[-1]["firewall_events"] = candidate_events(result.candidates)
        if routing is not None:
            tasks[-1]["routing"] = routing
        if decision:
            tasks[-1].update(decision)
        if refused:
            from nexus_expanse.abstention import REFUSAL

            tasks[-1].update(selected_hex=REFUSAL.hex(), greedy_hex=None, passed=False, passed_tests=0,
                             error=decision["abstention_reason"])
            continue
        if code:
            tasks[-1]["code_repair"] = result.process
        if process:
            tasks[-1]["process_verification"] = result.process
    for index, task in enumerate(pack.agent_tasks, len(pack.tasks)):
        with _agent_policy(task, index, engine, agent_engine, agent_scripts, candidates, router,
                           agent_monitor, abstention, data_firewall) as (policy, routing):
            report = evaluate_task(task, policy, normalize=_short_answer,
                                   self_monitor=agent_monitor, tool_timeout=tool_timeout,
                                   data_firewall=data_firewall)
        del policy
        if routing is not None:
            report["routing"] = routing
        tasks.append(report)
        counts[task.suite]["total"] += 1
        counts[task.suite]["passed"] += int(report["passed"])
        decoded += report["agent"]["decoded_bytes"]
        donor_calls += report["agent"]["donor_forward_calls"]
    for suite, board in counts.items():
        board["score"] = board["passed"] / board["total"] if board["total"] else None
        if suite in AGENT_SUITES:
            board["pass_at_1"] = board["score"]
    if "data_analytics_proxy" in counts:
        counts["data_analytics_proxy"]["categories"] = {
            category: dict(passed=sum(t["passed"] for t in tasks if t.get("suite") == "data_analytics_proxy"
                                      and t.get("category") == category),
                           total=sum(t.get("suite") == "data_analytics_proxy" and t.get("category") == category
                                     for t in tasks))
            for category in sorted({t["category"] for t in tasks if t.get("suite") == "data_analytics_proxy"})
        }
    source = dict(snapshot_sha256=engine.snapshot_sha256) if router is None else router.source()
    if abstention is not None:
        source["abstained_tasks"] = sum(bool(row.get("abstained", row.get("agent", {}).get("abstained"))) for row in tasks)
    return dict(overall=_aggregate(list(counts.values())),
                tiers={tier: _aggregate([counts[suite] for suite in group]) for tier, group in tiers.items()},
                suites=counts, tasks=tasks, unsupported=list(pack.unsupported),
                decoded_bytes=decoded, donor_forward_calls=donor_calls, **source)


@contextmanager
def _agent_policy(task, index, engine, agent_engine, scripts, candidates, router, agent_monitor,
                  abstention=None, data_firewall=False):
    if scripts is not None and abstention is None:
        yield scripts[task.suite, task.id], None
        return
    from nexus_expanse.self_monitor import DecodeMonitor

    session = (nullcontext((agent_engine or engine, None)) if router is None
               else router.session(task.prompt.encode("utf-8"), _routing_labels(task.suite),
                                   monitor_factory=DecodeMonitor if agent_monitor else None))
    with session as (active, routing):
        if scripts is not None:
            yield ScriptedPolicy(scripts[task.suite, task.id].actions, confidence_engine=active,
                                 abstention=abstention), routing
        else:
            yield SearchPolicy(active, candidates=candidates, seed=SEED + 2_048 * index,
                               abstention=abstention, data_firewall=data_firewall), routing
