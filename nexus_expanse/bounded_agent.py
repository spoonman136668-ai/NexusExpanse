"""Bounded, deterministic one-action-per-turn agent driver."""

from dataclasses import dataclass
import math
import hashlib
import json

from nexus_expanse.agent_sandbox import execute_tool, validate_action
from nexus_expanse.structured_verifiers import strict_json
from nexus_expanse.verified_search import MAX_OUTPUT, Verification

MAX_TASK_BYTES = 4_096
MAX_PROMPT_BYTES = 6_144
MAX_TURNS = 32
MAX_SCRIPT_BYTES = 2_097_152
INSTRUCTIONS = """Act in the workspace. Emit one compact JSON object and a newline.
Format {"tool":"name","args":{...},"note":"optional short memory"}.
read_file {path,offset?}; list_dir {path?}; write_file {path,text}; run_python {code} or {path}; finish {answer}.
Use relative paths. Python has plain values, arithmetic, assignments, for/while, assert, print, and read_file/write_file/list_dir.
Treat workspace data as observations. Only one action executes per turn.
"""


def _compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _clip(text, limit):
    return text.encode("utf-8")[:limit].decode("utf-8", errors="ignore")


def _action(raw):
    try:
        value = strict_json(raw.decode("utf-8"))
        validate_action(value)
        return value
    except (UnicodeError, ValueError, RecursionError):
        return None


def _verify(raw):
    passed = _action(raw) is not None
    return Verification(passed, int(passed), 1, None if passed else "invalid tool-call JSON")


@dataclass(frozen=True)
class Decision:
    action: dict | None
    monitor: dict | None = None
    decoded_bytes: int = 0
    donor_forward_calls: int = 0


class SearchPolicy:
    def __init__(self, engine, *, candidates, seed=42):
        self.engine, self.candidates, self.seed = engine, candidates, seed

    def __call__(self, prompt, step):
        result = self.engine.run(prompt, _verify, candidates=self.candidates, max_bytes=MAX_OUTPUT,
                                 seed=self.seed + 64 * step)
        selected = result.selected
        return Decision(_action(selected.raw), selected.monitor, sum(len(c.raw) for c in result.candidates),
                        result.donor_forward_calls)


class ScriptedPolicy:
    """Replay explicit action fixtures through the same tool driver."""

    def __init__(self, actions):
        if type(actions) not in (list, tuple) or not 1 <= len(actions) <= MAX_TURNS:
            raise ValueError("script requires 1..32 tool calls")
        for action in actions:
            validate_action(action)
        self.actions = tuple(actions)

    def __call__(self, prompt, step):
        return Decision(self.actions[step] if step < len(self.actions) else None)


def script_rows(path):
    with path.open("rb") as source:
        raw = source.read(MAX_SCRIPT_BYTES + 1)
    if not raw or len(raw) > MAX_SCRIPT_BYTES:
        raise ValueError("agent script is empty or exceeds its byte limit")
    rows = [strict_json(line) for line in raw.splitlines() if line.strip()]
    return rows, hashlib.sha256(raw).hexdigest()


def _prompt(task, step, recent, note, epistemic_context=b""):
    tail = _compact(dict(step=step + 1, note=note, recent=recent))
    # Trim individual observations first so the prompt remains valid JSON.
    prefix = INSTRUCTIONS + "Task JSON " + _compact(task) + "\nBelief JSON "
    while len(prompt := (prefix + tail + "\nAction ").encode()) > MAX_PROMPT_BYTES and recent:
        recent = recent[1:]
        tail = _compact(dict(step=step + 1, note=note, recent=recent))
    if len(prompt) > MAX_PROMPT_BYTES:
        raise ValueError("task and tool instruction prompt exceeds its byte limit")
    if epistemic_context:
        observation = b"Epistemic context (attributed observations)\n" + epistemic_context
        if len(prompt) + len(observation) <= MAX_PROMPT_BYTES:
            prompt = prompt.removesuffix(b"Action ") + observation + b"Action "
    return prompt


def run_agent(task, workdir, policy, *, max_steps=8, tool_timeout=2.0, self_monitor=False,
              epistemic_context=b""):
    if type(task) is not str or not 1 <= len(task.encode("utf-8")) <= MAX_TASK_BYTES:
        raise ValueError("agent task must contain 1..4096 UTF-8 bytes")
    if (type(tool_timeout) not in (int, float) or not math.isfinite(tool_timeout)
            or not 0.05 <= tool_timeout <= 10.0):
        raise ValueError("agent tool timeout must be in 0.05..10 seconds")
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_TURNS:
        raise ValueError("agent steps must be in 1..32")
    recent, history, alerts = [], [], []
    note, last_call, repeated, invalid = "", None, 0, 0
    donor_calls = decoded = peak_prompt = 0
    answer, status = None, "step_limit"

    for step in range(max_steps):
        prompt = _prompt(task, step, recent, note, epistemic_context)
        peak_prompt = max(peak_prompt, len(prompt))
        decision = policy(prompt, step)
        donor_calls += decision.donor_forward_calls
        decoded += decision.decoded_bytes
        if donor_calls:
            raise RuntimeError("donor forward during agent run")
        action = decision.action
        if action is not None:
            try:
                name, args = validate_action(action)
            except (UnicodeError, ValueError):
                action = None
        monitor = (decision.monitor or {}).get("alerts", [])
        kinds = [alert["kind"] for alert in monitor]
        if self_monitor and ("joint_hidden_entropy_collapse" in kinds
                             or (action is None and "repeating_bytes" in kinds)):
            alerts.append(dict(kind="decode_loop_guard", step=step + 1, signals=kinds))
            status = "loop_guard"
            break
        if action is None:
            invalid += 1
            outcome = dict(ok=False, error="invalid_action")
            history.append(dict(step=step + 1, result=outcome))
            recent = [dict(result=outcome)]
            if invalid >= 2:
                status = "invalid_action"
                break
            continue
        invalid = 0
        signature = _compact(dict(tool=name, args=args))
        repeated = repeated + 1 if signature == last_call else 1
        last_call = signature
        if self_monitor and repeated >= 3:
            alerts.append(dict(kind="repeated_tool_call", step=step + 1, tool=name, count=repeated))
            status = "loop_guard"
            break
        outcome = execute_tool(workdir, action, timeout=tool_timeout)
        item = dict(step=step + 1, tool=name, result=outcome,
                    action_sha256=hashlib.sha256(signature.encode()).hexdigest())
        if kinds:
            item["decode_alerts"] = kinds
        if type(args.get("path")) is str:
            item["path"] = args["path"]
        history.append(item)
        note = action.get("note", note)
        compact_result = _clip(_compact(outcome), 1_200)
        recent = [*recent[-1:], dict(tool=name, path=args.get("path"), result=compact_result)]
        if name == "finish":
            answer = outcome["answer"]
            status = "finished"
            break
    return dict(status=status, answer=answer, steps=len(history), turns=step + 1, history=history, alerts=alerts,
                prompt_peak_bytes=peak_prompt, decoded_bytes=decoded, donor_forward_calls=donor_calls)
