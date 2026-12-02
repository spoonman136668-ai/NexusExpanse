"""Reference-blind confidence signals for bounded byte search."""

from collections import defaultdict
from dataclasses import dataclass
import math
import re

from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.process_verifier import _answer_key, _final_text, inspect_candidate
from nexus_expanse.structured_verifiers import final_answer

REFUSAL = b"I don't have enough confidence to answer. Please clarify or provide more evidence."


@dataclass(frozen=True)
class Thresholds:
    max_bpb: float | None = None
    min_consensus: float | None = None

    def __post_init__(self):
        if self.max_bpb is not None and (not math.isfinite(self.max_bpb) or self.max_bpb < 0):
            raise ValueError("abstain-max-bpb must be finite and nonnegative")
        if self.min_consensus is not None and not 0 <= self.min_consensus <= 1:
            raise ValueError("abstain-min-consensus must be in [0, 1]")

    def decide(self, bits, share):
        reasons = []
        if self.max_bpb is not None and bits > self.max_bpb:
            reasons.append("prompt_bpb_above_max")
        if self.min_consensus is not None and share < self.min_consensus:
            reasons.append("consensus_below_min")
        return dict(abstained=bool(reasons), abstention_reason="+".join(reasons) or None,
                    prompt_bpb=bits, consensus_share=share)


def prompt_bpb(engine, prompt):
    """Score the prompt causally with the active snapshot and no online updates."""
    if not prompt:
        raise ValueError("abstention requires a nonempty prompt")
    with forbid_donor_forward():
        model = engine._restore()
        model.reset_context()
        losses = [8.0]
        for previous, byte in zip(prompt, prompt[1:]):
            probability = float(model.step(previous, adapt=False).mixed[byte])
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("invalid causal prompt probability")
            losses.append(-math.log2(max(probability, 1e-300)))
    return math.fsum(losses) / len(prompt)


def canonical_answer(raw, *, math_task=False, allow_think=False, code=False, numeric=False):
    if math_task and allow_think and raw.lstrip().startswith(b"<think>"):
        inspected = inspect_candidate(raw)
        if inspected["false_equations"]:
            return None
    answer = final_answer(raw.lstrip()) if allow_think else raw
    if not answer:
        return None
    try:
        text = answer.decode("utf-8")
    except UnicodeError:
        return None
    if any(ord(ch) < 32 and ch not in "\r\n\t" or ord(ch) == 127 for ch in text):
        return None
    if math_task:
        key = _answer_key(_final_text(text))
        return key if not numeric or key and re.fullmatch(r"-?\d+(?:/\d+)?", key) else None
    return (text.rstrip() if code else " ".join(text.split())) or None


def consensus_share(candidates, canonical):
    """Normalize likelihood across all proposals, including invalid ones."""
    weights = [candidate.logprob for candidate in candidates if math.isfinite(candidate.logprob)]
    if not weights:
        return 0.0
    peak = max(weights)
    groups = defaultdict(list)
    for candidate in candidates:
        if math.isfinite(candidate.logprob):
            answer = canonical(candidate.raw)
            if answer is not None:
                groups[answer].append(math.exp(candidate.logprob - peak))
    return max(map(math.fsum, groups.values()), default=0.0) / math.fsum(
        math.exp(weight - peak) for weight in weights)


def assess(engine, prompt, result, thresholds, canonical):
    return thresholds.decide(prompt_bpb(engine, prompt), consensus_share(result.candidates, canonical))


def reference_blind_pool(engine, prompt, replay, result, **decode):
    """Use a fixed ungraded pool if staged replay may stop on verifier signals."""
    if replay is None:
        return result
    from copy import copy

    from nexus_expanse.verified_search import ungraded_candidate

    if replay.config is not None:
        decode.update((key, replay.config[key]) for key in ("temperature", "top_p"))
        decode["candidates"] = replay.config["K"]
    isolated = copy(engine)
    # Computing confidence must not repeat inline side effects.
    isolated.inline_tools = False
    return isolated.run(prompt, ungraded_candidate, **decode)
