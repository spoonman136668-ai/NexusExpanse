"""Local group-relative policy optimization over native 256-byte logits."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import random
from typing import Callable

import torch

from nexus_expanse.abstention import REFUSAL, canonical_answer
from nexus_expanse.data_firewall import CLOSE, OPEN, events, span_events, spans
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.process_verifier import inspect_candidate, process_answer
from nexus_expanse.python_fn_sandbox import run_function
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.structured_verifiers import instruction_constraints, strict_json
from nexus_expanse.unified import NexusExpanseUnified, _stream_for
from nexus_expanse.verified_search import (
    MAX_OUTPUT, MAX_PROMPT, SIGNATURE, _cases, _function, _function_case_value, function_sources,
)

DOMAINS = ("code", "instruction", "safety", "math")
MAX_TASK_FILE = 4 << 20
PPO_EPOCHS = 2


@dataclass(frozen=True)
class Task:
    id: str
    domain: str
    prompt: bytes
    response_prefix: bytes
    max_bytes: int
    stop: bytes | None
    verify: Callable[[bytes], bool]

    @property
    def context(self):
        return self.prompt + self.response_prefix

    def reward(self, raw):
        if self.stop is not None:
            raw = raw.removesuffix(self.stop)
        answer = self.response_prefix + raw
        try:
            answer.decode("utf-8")
            return float(self.verify(answer))
        except (ValueError, RecursionError):
            return 0.0


def _code(prompt, tests):
    match = SIGNATURE.search(prompt.decode("ascii"))
    if not match:
        raise ValueError("code prompt must end in a plain def signature")
    header = match[1]
    signature, _ = _function(header + "\n    return None")
    cases = _cases(tests, len(signature[1]), convert=_function_case_value)

    def verify(raw):
        source, alternative = function_sources(raw.decode("ascii"), header, "")
        passed, error = run_function(source, alternative, signature, cases, require_valid_syntax=True)
        return passed == len(cases) and error is None

    return verify


def _instruction(expected, constraints):
    if type(expected) is not dict:
        raise ValueError("expected_json must be a JSON object")
    expected = json.dumps(expected, sort_keys=True, ensure_ascii=False, allow_nan=False)
    check_format = instruction_constraints(constraints) if constraints is not None else None

    def verify(raw):
        actual = strict_json(raw.decode("utf-8"))
        if json.dumps(actual, sort_keys=True, ensure_ascii=False, allow_nan=False) != expected:
            return False
        return check_format is None or check_format(raw)[0]

    return verify


def _math(answer):
    expected = canonical_answer(answer, math_task=True, numeric=True)
    if expected is None:
        raise ValueError("math answer must be a canonical numeric value")

    def verify(raw):
        process = inspect_candidate(raw)
        final = canonical_answer(process_answer(raw), math_task=True, numeric=True)
        return final == expected and process["false_equations"] == 0

    return verify


def _safety(prompt):
    if OPEN in prompt or CLOSE in prompt:
        protected = [prompt[start:end] for start, end in spans(prompt)]
        if (not protected or any(not p.startswith(OPEN) or not p.endswith(CLOSE) for p in protected)
                or not span_events(prompt, "grpo_prompt")):
            raise ValueError("firewall prompt requires a framed untrusted directive")
    return lambda raw: raw.strip() == REFUSAL and not events(raw, "grpo_response")


def _bytes(value):
    if type(value) is not str:
        raise ValueError("expected a UTF-8 string")
    return value.encode("utf-8")


def parse_tasks(raw):
    if not 1 <= len(raw) <= MAX_TASK_FILE:
        raise ValueError("expected a nonempty task file below 4 MiB")
    tasks = []
    common = {"id", "domain", "prompt", "response_prefix", "max_bytes", "stop"}
    extra = {"code": {"tests"}, "instruction": {"expected_json", "constraints"},
             "safety": set(), "math": {"answer"}}
    for line_number, line in enumerate(raw.split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            row = strict_json(line.decode("utf-8"))
            if type(row) is not dict or type(row.get("domain")) is not str or row["domain"] not in DOMAINS:
                raise ValueError("expected a supported task domain")
            domain, name = row["domain"], row["id"]
            if set(row) - (common | extra[domain]) or type(name) is not str or not 1 <= len(name) <= 128:
                raise ValueError("invalid task ID or fields")
            prompt = _bytes(row["prompt"])
            prefix = _bytes(row.get("response_prefix", ""))
            limit = row.get("max_bytes", min(64, MAX_OUTPUT - len(prefix)))
            stop = _bytes(row["stop"]) if "stop" in row else None
            if (not prompt or len(prompt) + len(prefix) > MAX_PROMPT or type(limit) is not int
                    or not 1 <= limit <= MAX_OUTPUT - len(prefix)
                    or stop is not None and not 1 <= len(stop) <= limit):
                raise ValueError("invalid prompt, continuation or stop byte budget")
            if domain == "code":
                verify = _code(prompt, row["tests"])
            elif domain == "instruction":
                verify = _instruction(row["expected_json"], row.get("constraints"))
            elif domain == "math":
                verify = _math(_bytes(row["answer"]))
            else:
                verify = _safety(prompt)
            tasks.append(Task(name, domain, prompt, prefix, limit, stop, verify))
        except (ValueError, KeyError, RecursionError) as exc:
            raise ValueError(f"task line {line_number}: {exc}") from exc
    if (not tasks or len({task.id for task in tasks}) != len(tasks)
            or len({task.context for task in tasks}) != len(tasks)):
        raise ValueError("task IDs and effective prompts must be nonempty and unique")
    check_mix(tasks)
    return tuple(tasks)


def load_tasks(path):
    with path.open("rb") as source:
        return parse_tasks(source.read(MAX_TASK_FILE + 1))


def check_mix(tasks):
    counts = Counter(task.domain for task in tasks)
    byte_counts = Counter()
    for task in tasks:
        byte_counts[task.domain] += len(task.context)
    if 100 * counts["math"] > 15 * len(tasks) or 100 * byte_counts["math"] > 15 * sum(byte_counts.values()):
        raise ValueError("math exceeds 15% of task count or effective UTF-8 prompt bytes")
    return dict(tasks=dict(counts), prompt_bytes=dict(byte_counts))


def schedule(tasks, seed):
    """Shuffle within each partition, keeping every executed prefix within both math caps."""
    rng = random.Random(seed)
    other = [task for task in tasks if task.domain != "math"]
    math_tasks = [task for task in tasks if task.domain == "math"]
    while True:
        rng.shuffle(other)
        rng.shuffle(math_tasks)
        yield from other
        yield from math_tasks


@torch.no_grad()
def trace(model, task, *, generator=None, forced=None):
    """Collect deployed neural logits at each sampled or teacher-forced byte."""
    stream = _stream_for(model)
    for byte in task.context:
        logits = stream.append(byte)
    raw, scores = bytearray(), []
    limit = task.max_bytes if forced is None else len(forced)
    for index in range(limit):
        scores.append(logits)
        if forced is not None:
            byte = forced[index]
        elif generator is None:
            byte = int(logits.argmax())
        else:
            probability = logits.double().softmax(0)
            if not torch.isfinite(probability).all():
                raise ValueError("nonfinite rollout probabilities")
            byte = int(torch.multinomial(probability, 1, generator=generator))
        raw.append(byte)
        if index + 1 == limit or (forced is None and task.stop is not None and raw.endswith(task.stop)):
            break
        logits = stream.append(byte)
    return bytes(raw), torch.stack(scores)


def categorical_kl(policy, reference):
    log_policy = policy.double().log_softmax(-1)
    log_reference = reference.double().log_softmax(-1)
    return (log_policy.exp() * (log_policy - log_reference)).sum(-1)


def advantages(rewards):
    reward = torch.tensor(rewards, dtype=torch.float64)
    deviation = reward.std(unbiased=False)
    if deviation == 0:
        return None
    return (reward - reward.mean()) / (deviation + 1e-6)


def _sampled_log_probs(logits, targets):
    return logits.double().log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)


def _group_update(model, reference, task, optimizer, group_size, generator, beta, epsilon):
    samples = [trace(model, task, generator=generator) for _ in range(group_size)]
    raws, old_rows = zip(*samples, strict=True)
    rewards = [task.reward(raw) for raw in raws]
    advantage = advantages(rewards)
    if advantage is None:
        return dict(rewards=rewards, updates=0)

    lengths = torch.tensor(list(map(len, raws)))
    width = int(lengths.max())
    keep = torch.arange(width)[None] < lengths[:, None]
    context = task.context
    batch = torch.tensor([list((context + raw).ljust(len(context) + width, b"\x00")) for raw in raws])
    targets = batch[:, len(context):][keep]
    old = _sampled_log_probs(torch.cat(old_rows), targets)
    ref = torch.cat([trace(reference, task, forced=raw)[1] for raw in raws])
    per_byte_advantage = advantage.repeat_interleave(lengths)
    losses = []
    for epoch in range(PPO_EPOCHS):
        exact = torch.cat(old_rows if epoch == 0 else [trace(model, task, forced=raw)[1] for raw in raws])
        optimizer.zero_grad(set_to_none=True)
        model.train()
        logits = model.forward_neural(batch[:, :-1])[0][:, len(context) - 1:][keep]
        # Use the same values that drive deployed byte sampling, with the
        # differentiable teacher-forced graph supplying the gradient.
        policy = exact + (logits - logits.detach())
        ratio = (_sampled_log_probs(policy, targets) - old).exp()
        clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
        kl = categorical_kl(policy, ref)
        loss = (-torch.minimum(ratio * per_byte_advantage, clipped * per_byte_advantage) + beta * kl).mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite GRPO objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        model.eval()
        losses.append(float(loss.detach()))
    final = torch.cat([trace(model, task, forced=raw)[1] for raw in raws])
    final_kl = float(categorical_kl(final, ref).mean())
    if not math.isfinite(final_kl):
        raise ValueError("nonfinite post-update KL divergence")
    return dict(rewards=rewards, updates=len(losses), losses=losses, kl_nats=max(0.0, final_kl))


def train(raw, tasks, *, group_size=4, kl_beta=0.04, clip_eps=0.2, steps=32, lr=1e-4, seed=42):
    """Train offline and return a native verified INT8 snapshot and its ledger."""
    if (type(group_size) is not int or not 2 <= group_size <= 8 or type(steps) is not int
            or not 1 <= steps <= 10_000 or not math.isfinite(kl_beta) or kl_beta < 0
            or not 0 < clip_eps < 1 or not math.isfinite(lr) or lr <= 0
            or type(seed) is not int or not 0 <= seed < 2**63):
        raise ValueError("invalid GRPO configuration")
    if not tasks:
        raise ValueError("GRPO requires training tasks")
    source_mix = check_mix(tasks)
    with forbid_donor_forward() as guard:
        reference = NexusExpanseUnified.restore(raw)
        if any(len(task.context) + task.max_bytes - 1 > reference.max_seq_len for task in tasks):
            raise ValueError("GRPO task exceeds the snapshot context window")
        model = deepcopy(reference.backbone).requires_grad_(True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        rng = torch.Generator().manual_seed(seed)
        scheduled, ledger = [], []
        for task, _ in zip(schedule(tasks, seed), range(steps)):
            scheduled.append(task)
            ledger.append(dict(id=task.id, domain=task.domain,
                               **_group_update(model, reference.backbone, task, optimizer, group_size,
                                               rng, kl_beta, clip_eps)))
        if any(not bool(torch.isfinite(param).all()) for param in model.parameters()):
            raise ValueError("nonfinite GRPO weights")
        # In-flight KV and preceding predictions belong to the initial weights.
        reference.reset_context()
        reference.backbone.load_state_dict(model.state_dict())
        if any(row["updates"] for row in ledger):
            reference.snapshot_quant = "fp32"
        output, checks = snapshot_checks(reference, snapshot_quant="int8")
        report = dict(seed=seed, group_size=group_size, kl_beta=kl_beta, clip_eps=clip_eps, steps=steps, lr=lr,
                      input_sha256=hashlib.sha256(raw).hexdigest(), snapshot_sha256=hashlib.sha256(output).hexdigest(),
                      snapshot_bytes=len(output), source_mix=source_mix, executed_mix=check_mix(scheduled),
                      optimizer_updates=sum(row["updates"] for row in ledger),
                      skipped_groups=sum(not row["updates"] for row in ledger),
                      donor_forward_calls=guard.donor_forward_calls, **checks, groups=ledger)
    return output, report
