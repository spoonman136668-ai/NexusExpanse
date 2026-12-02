"""Bounded JSONL transport between the byte agent and an external harness."""

from dataclasses import dataclass
import hashlib
from itertools import count
import re

from nexus_expanse.agent_sandbox import path_parts, validate_action
from nexus_expanse.bounded_agent import MAX_PROMPT_BYTES, MAX_TASK_BYTES, MAX_TURNS, _compact, _prompt, run_agent
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.structured_verifiers import strict_json

SCHEMA = "nexus-harbor-bridge-v1"
SUITES = ("terminal_bench", "terminal_bench_science", "deep_swe", "frontier_swe", "automation_bench_public")
MODES = ("offline_mock", "live_external")
SWE = {"deep_swe", "frontier_swe"}
DOMAINS = dict(terminal_bench="coding", terminal_bench_science="science",
               deep_swe="coding", frontier_swe="coding", automation_bench_public="general")
MAX_TASKS = 64
MAX_LINE = 1 << 20
MAX_OBSERVATION = 16 << 10
KEY = re.compile(r"[a-zA-Z0-9_.-]{1,80}\Z")
SHA = re.compile(r"[0-9a-f]{40}\Z")
BUFFERED_ACTIONS = {"read_file", "list_dir", "write_file", "finish"}


def encode(value):
    return _compact(value).encode("utf-8") + b"\n"


def _fields(row, required, optional=()):
    if type(row) is not dict or set(required) - row.keys() or row.keys() - set(required) - set(optional):
        raise ValueError("unexpected fields in harness frame")


def _key(value):
    if type(value) is not str or not KEY.fullmatch(value):
        raise ValueError("harness identifier must be 1..80 ASCII letters, digits or ._-")
    return value


def _relative(path, *, directory=False):
    path_parts(path, directory=directory)
    if any(ord(character) < 32 or character == "\x7f" for character in path):
        raise ValueError("unexpected control character in harness path")


def _unique_list(value, validate):
    if type(value) is not list or len(value) > 32:
        raise ValueError("harness capability list must contain at most 32 items")
    for item in value:
        validate(item)
    if len(set(value)) != len(value):
        raise ValueError("duplicate harness capability")
    return tuple(value)


@dataclass(frozen=True)
class BridgeTask:
    id: str
    instruction: str
    checks: tuple[str, ...]
    write_paths: tuple[str, ...]
    suite: str

    @classmethod
    def read(cls, row, suite):
        _fields(row, {"id", "instruction"}, {"checks", "write_paths"})
        instruction = row["instruction"]
        if type(instruction) is not str or not instruction.strip() or len(instruction.encode()) > MAX_TASK_BYTES:
            raise ValueError("harness instruction must contain 1..4096 UTF-8 bytes")
        checks = _unique_list(row.get("checks", []), _key)
        paths = _unique_list(row.get("write_paths", []), _relative)
        return cls(_key(row["id"]), instruction, checks, paths, suite)

    def instructions(self):
        checks = "run_check {name}; " if self.checks else ""
        diff = "repo_diff {}; " if self.suite in SWE else ""
        return ("Emit one compact JSON action and a newline. Format "
                '{"tool":"name","args":{...},"note":"optional memory"}.\n'
                "read_file {path,offset?}; list_dir {path?}; write_file {path,text}; "
                f"{checks}{diff}finish {{answer}}. Paths are relative.\n"
                f"Named checks: {_compact(self.checks)}. Writable paths: {_compact(self.write_paths)}.\n")

    def validate(self, action):
        _fields(action, {"tool", "args"}, {"note"})
        name, args = action["tool"], action["args"]
        note = action.get("note", "")
        if type(name) is not str or type(args) is not dict or type(note) is not str or len(note.encode()) > 160:
            raise ValueError("invalid harness action")
        if name in BUFFERED_ACTIONS:
            validate_action(action)
            if "path" in args:
                _relative(args["path"], directory=name == "list_dir")
            if name == "write_file" and args["path"] not in self.write_paths:
                raise ValueError("write path was not granted by the task")
        elif name == "run_check":
            _fields(args, {"name"})
            if args["name"] not in self.checks:
                raise ValueError("unknown named harness check")
        elif name != "repo_diff" or self.suite not in SWE or args:
            raise ValueError("unsupported harness action")
        return name, args


def _read(source, kind):
    raw = source.readline(MAX_LINE + 1)
    if not raw.endswith(b"\n") or len(raw) > MAX_LINE:
        raise ValueError("missing, oversized or unterminated harness frame")
    try:
        row = strict_json(raw.decode("utf-8"))
    except (RecursionError, UnicodeError, ValueError) as exc:
        raise ValueError("invalid harness JSONL") from exc
    if type(row) is not dict or row.get("type") != kind:
        raise ValueError(f"expected harness {kind} frame")
    return row


def _write(sink, row):
    sink.write(encode(row))
    sink.flush()


def _observation(row, task, action_id):
    _fields(row, {"type", "task_id", "action_id", "ok"}, {"text", "data_hex"})
    if (row["task_id"] != task.id or type(row["action_id"]) is not int
            or row["action_id"] != action_id or type(row["ok"]) is not bool):
        raise ValueError("harness observation does not match a pending action")
    if ("text" in row) == ("data_hex" in row):
        raise ValueError("observation requires exactly one of text or data_hex")
    if "text" in row:
        text = row["text"]
        if type(text) is not str:
            raise ValueError("invalid harness observation text")
        size = len(text.encode("utf-8"))
    else:
        value = row["data_hex"]
        if type(value) is not str or len(value) > MAX_OBSERVATION * 2:
            raise ValueError("invalid harness observation hex")
        raw = bytes.fromhex(value)
        if raw.hex() != value.lower():
            raise ValueError("harness hexadecimal observations must contain contiguous byte pairs")
        size = len(raw)
        text = raw.decode("utf-8", errors="backslashreplace")
    if size > MAX_OBSERVATION:
        raise ValueError("harness observation exceeds its byte budget")
    return dict(ok=row["ok"], text=text)


def _executor(source, sink, task):
    action_ids = count(1)

    def execute(_workspace, action, **_options):
        name, args = task.validate(action)
        if name == "finish":
            return dict(ok=True, answer=args["answer"])
        action_id = next(action_ids)
        _write(sink, dict(type="action", task_id=task.id, action_id=action_id, tool=name, args=args))
        return _observation(_read(source, "observation"), task, action_id)

    return execute


def serve(source, sink, policy_session, *, suite, harness_mode, git_commit_sha, git_dirty=False,
          max_steps=8, data_firewall=False, self_monitor=False, receipt_path=None, decode_settings=None):
    """Process one bound task pack. The harness alone executes allowed actions and grades."""
    if suite not in SUITES or harness_mode not in MODES or not SHA.fullmatch(git_commit_sha):
        raise ValueError("invalid harness suite, mode or source provenance")
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_TURNS:
        raise ValueError("harness step budget must be in 1..32")
    begin = _read(source, "begin")
    _fields(begin, {"type", "schema", "suite", "harness_mode", "tasks"})
    if (begin["schema"] != SCHEMA or begin["suite"] != suite or begin["harness_mode"] != harness_mode
            or type(begin["tasks"]) is not list or not 1 <= len(begin["tasks"]) <= MAX_TASKS):
        raise ValueError("invalid harness task pack")
    tasks = [BridgeTask.read(row, suite) for row in begin["tasks"]]
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError("duplicate task identifier")
    for task in tasks:
        _prompt(task.instruction, 0, [], "", data_firewall=data_firewall, instructions=task.instructions())
    digest = hashlib.sha256(encode(begin["tasks"])).hexdigest()
    _write(sink, dict(type="ready", schema=SCHEMA, suite=suite, harness_mode=harness_mode,
                      tasks_sha256=digest, total=len(tasks)))
    results, firewall_events = [], []
    with forbid_donor_forward() as guard:
        for task in tasks:
            with policy_session(task) as (policy, snapshot):
                outcome = run_agent(task.instruction, None, policy, max_steps=max_steps,
                                    data_firewall=data_firewall, self_monitor=self_monitor,
                                    validate=task.validate, execute=_executor(source, sink, task),
                                    instructions=task.instructions())
            if outcome["prompt_peak_bytes"] > MAX_PROMPT_BYTES or outcome["donor_forward_calls"]:
                raise RuntimeError("native agent violated harness bounds")
            detected = [dict(event, task_id=task.id) for event in outcome.get("firewall_events", ())]
            firewall_events.extend(detected)
            _write(sink, dict(type="result", task_id=task.id, status=outcome["status"],
                              answer=outcome["answer"], turns=outcome["turns"], firewall_events=detected,
                              **{key: outcome[key] for key in ("abstained", "abstention_reason", "prompt_bpb",
                                                             "consensus_share") if key in outcome}))
            grade = _read(source, "grade")
            _fields(grade, {"type", "task_id", "passed"})
            if grade["task_id"] != task.id or type(grade["passed"]) is not bool:
                raise ValueError("harness grade does not match the completed task")
            results.append(dict(task_id=task.id, passed=grade["passed"] and outcome["status"] == "finished",
                                status=outcome["status"], turns=outcome["turns"],
                                peak_belief_bytes=outcome["prompt_peak_bytes"], **snapshot))
    receipt = dict(schema=SCHEMA, suite=suite, tasks_sha256=digest, harness_mode=harness_mode,
                   score_scope="synthetic_protocol" if harness_mode == "offline_mock" else "external_harness_reported",
                   git_commit_sha=git_commit_sha, git_dirty=git_dirty, passed=sum(row["passed"] for row in results),
                   total=len(results), firewall_events=firewall_events, donor_forward_calls=guard.donor_forward_calls,
                   max_steps=max_steps, max_belief_bytes=MAX_PROMPT_BYTES, data_firewall=data_firewall,
                   self_monitor=self_monitor, tasks=results)
    if decode_settings is not None:
        receipt["decode"] = decode_settings
    if receipt_path is not None:
        with receipt_path.open("ab") as file:
            file.write(encode(receipt))
    _write(sink, {"type": "receipt", **receipt})
    return receipt
