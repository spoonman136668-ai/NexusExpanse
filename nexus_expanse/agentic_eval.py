"""One-rollout workspace grading and bounded text retrieval for Tier 3."""

from dataclasses import dataclass
from pathlib import Path
import re
import tempfile

from nexus_expanse.agent_sandbox import MAX_CODE, MAX_FILE, execute_tool, path_parts
from nexus_expanse.bounded_agent import MAX_TASK_BYTES, MAX_TURNS, ScriptedPolicy, run_agent, script_rows

AGENT_SUITES = ("terminal_sandbox", "long_doc_qa")
MAX_DOC_BYTES = 131_072
CHUNK_SIZE = 768
CHUNK_OVERLAP = 96


@dataclass(frozen=True)
class AgentTask:
    id: str
    suite: str
    prompt: str
    files: tuple
    tests: tuple
    answer: str | None
    max_steps: int
    suggested: tuple = ()


def _text(value, limit):
    if type(value) is not str or not 1 <= len(value.encode("utf-8")) <= limit or not value.strip():
        raise ValueError("missing or oversized Tier 3 text")
    return value


def _chunks(document):
    raw = document.encode("utf-8")
    start = 0
    while start < len(raw):
        end = min(len(raw), start + CHUNK_SIZE)
        while end < len(raw) and raw[end] & 0xC0 == 0x80:
            end -= 1
        yield raw[start:end].decode("utf-8")
        if end == len(raw):
            break
        start = end - CHUNK_OVERLAP
        while raw[start] & 0xC0 == 0x80:
            start += 1


def _words(text):
    return set(re.findall(r"\w+", text.casefold()))


def make_task(row, ident):
    suite = row["suite"]
    prompt = _text(row.get("prompt"), MAX_TASK_BYTES - 256)
    max_steps = row.get("max_steps", 8)
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_TURNS:
        raise ValueError("invalid agent task step limit")
    if suite == "terminal_sandbox":
        initial, tests = row.get("files", {}), row.get("tests")
        if type(initial) is not dict or len(initial) > 32 or type(tests) is not list or not 1 <= len(tests) <= 16:
            raise ValueError("terminal task needs bounded files and a list of Python test scripts")
        for path, text in initial.items():
            parts = path_parts(path)
            if any("/".join(parts[:i]) in initial for i in range(1, len(parts))):
                raise ValueError("terminal workspace files overlap a directory")
            if type(text) is not str or len(text.encode("utf-8")) > MAX_FILE:
                raise ValueError("invalid terminal fixture file")
        return AgentTask(ident, suite, prompt, tuple(sorted(initial.items())),
                         tuple(_text(code, MAX_CODE) for code in tests), None, max_steps)
    document = _text(row.get("document"), MAX_DOC_BYTES)
    answer = _text(row.get("answer"), 512)
    files = tuple((f"chunks/{index:04d}.txt", chunk) for index, chunk in enumerate(_chunks(document)))
    terms = _words(prompt)
    ranked = sorted(files, key=lambda row: (-len(terms & _words(row[1])), row[0]))
    suggested = tuple(path for path, _ in ranked[:4])
    prompt += "\nRead retrieved text with read_file, then finish with the exact short answer. Suggested: " + ", ".join(suggested)
    return AgentTask(ident, suite, prompt, files, (), answer, max_steps, suggested)


def load_agent_scripts(path, tasks):
    rows, sha = script_rows(path)
    policies = {}
    allowed = {(task.suite, task.id) for task in tasks}
    for row in rows:
        if type(row) is not dict or set(row) != {"suite", "id", "actions"}:
            raise ValueError("agent script row requires suite, id and actions")
        if type(row["suite"]) is not str or type(row["id"]) not in (str, int):
            raise ValueError("agent script row has an invalid task identity")
        key = row["suite"], str(row["id"])
        if key not in allowed or key in policies:
            raise ValueError("agent script task is unknown or duplicated")
        policies[key] = ScriptedPolicy(row["actions"])
    if set(policies) != allowed or not allowed:
        raise ValueError("agent scripts must cover exactly the runnable Tier 3 tasks")
    return policies, sha


def evaluate_task(task, policy, *, normalize, self_monitor=False, tool_timeout=2.0, data_firewall=False):
    with tempfile.TemporaryDirectory(prefix="nexus-tier3-") as directory:
        root = Path(directory)
        for path, content in task.files:
            target = root.joinpath(*path_parts(path))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8", newline="")
        outcome = run_agent(task.prompt, root, policy, max_steps=task.max_steps, tool_timeout=tool_timeout,
                            self_monitor=self_monitor, data_firewall=data_firewall)
        if task.suite == "terminal_sandbox":
            tests = [execute_tool(root, dict(tool="run_python", args=dict(code=code)), timeout=tool_timeout, grading=True)
                     for code in task.tests]
            passed_tests, total_tests = sum(result["ok"] for result in tests), len(tests)
            passed = passed_tests == total_tests
            if outcome.get("abstained"):
                passed, passed_tests = False, 0
        else:
            expected = normalize(task.answer)
            passed = bool(expected and outcome["status"] == "finished" and normalize(outcome["answer"]) == expected)
            passed_tests, total_tests = int(passed), 1
            tests = []
    return dict(suite=task.suite, id=task.id, mode="pass_at_1", passed=passed, passed_tests=passed_tests,
                total_tests=total_tests, trial_count=1, grader=tests,
                suggested_chunks=task.suggested, agent=outcome)
