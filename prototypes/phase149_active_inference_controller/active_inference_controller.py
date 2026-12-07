"""Standalone finite-hypothesis, one-step expected-free-energy controller."""
from dataclasses import dataclass
import math
import random
from typing import Callable

import torch
from torch import nn


def distribution(values):
    p = torch.as_tensor(values, dtype=torch.float64, device="cpu").detach().clone()
    if p.ndim != 1 or not p.numel() or not torch.isfinite(p).all() or (p < 0).any():
        raise ValueError("invalid probability vector")
    total = p.sum()
    if not torch.isfinite(total) or total <= 0:
        raise ValueError("zero or invalid probability mass")
    return p / total


def entropy(p):
    positive = p[p > 0]
    return float(-(positive * positive.log()).sum())


@dataclass(frozen=True)
class Action:
    name: str
    outcomes: tuple[bytes, ...]
    likelihood: torch.Tensor  # [hypothesis, observation]
    cost: float = 0.0

    def __post_init__(self):
        m = torch.as_tensor(self.likelihood, dtype=torch.float64, device="cpu").detach().clone()
        if (not self.name or not self.outcomes or len(set(self.outcomes)) != len(self.outcomes)
                or any(not isinstance(o, bytes) for o in self.outcomes)
                or m.ndim != 2 or m.shape[1] != len(self.outcomes) or not m.shape[0]
                or not torch.isfinite(m).all() or (m < 0).any()
                or not torch.allclose(m.sum(1), torch.ones(m.shape[0], dtype=m.dtype), atol=1e-12, rtol=0)
                or not math.isfinite(self.cost) or self.cost < 0):
            raise ValueError("invalid action model")
        object.__setattr__(self, "likelihood", m / m.sum(1, keepdim=True))


def posterior(prior, action, observation):
    q = distribution(prior)
    if len(q) != action.likelihood.shape[0] or observation not in action.outcomes:
        raise ValueError("unknown observation or hypothesis dimension")
    return distribution(q * action.likelihood[:, action.outcomes.index(observation)])


def score(prior, action, beta=1.0):
    """Expected MAP error + query cost - beta * mutual information (nats)."""
    q = distribution(prior)
    if len(q) != action.likelihood.shape[0] or not math.isfinite(beta) or beta < 0:
        raise ValueError("invalid score inputs")
    joint = q[:, None] * action.likelihood
    predictive = joint.sum(0)
    conditional = sum(float(p) * entropy(joint[:, j] / p)
                      for j, p in enumerate(predictive) if p > 0)
    gain = entropy(q) - conditional
    if gain < -1e-12:
        raise ArithmeticError("negative mutual information")
    gain = max(0.0, gain)
    risk = max(0.0, 1.0 - float(joint.max(0).values.sum())) + action.cost
    return risk - beta * gain, risk, gain


@dataclass(frozen=True)
class Result:
    posterior: tuple[float, ...]
    hypothesis: int
    reason: str
    trace: tuple[tuple[str, bytes], ...]

    @property
    def steps(self):
        return len(self.trace)


class ActiveInferenceController(nn.Module):
    """No neural weights; only an injected, allowlisted diagnostic interface.

    Every action is single-use per episode. Unknown/impossible observations or
    callback exceptions abort; no retries, no shell execution, no hidden tools.
    """
    def __init__(self, beta=1.0, tau_solve=0.90, budget=5):
        super().__init__()
        if (not math.isfinite(beta) or beta < 0 or not 0.5 < tau_solve <= 1
                or type(budget) is not int or budget < 0):
            raise ValueError("invalid controller configuration")
        self.beta, self.tau_solve, self.budget = beta, tau_solve, budget

    @torch.no_grad()
    def run(self, prior, actions, observe: Callable[[str], bytes], policy="active", seed=0):
        q = distribution(prior)
        remaining = list(actions)
        if policy not in ("active", "goal", "random"):
            raise ValueError("unknown policy")
        if (len({a.name for a in remaining}) != len(remaining)
                or any(a.likelihood.shape[0] != len(q) for a in remaining)):
            raise ValueError("invalid action menu")
        rng = random.Random(seed)
        trace = []
        while True:
            confidence, guess = q.max(0)
            if confidence >= self.tau_solve:
                reason = "confidence"
                break
            if len(trace) >= self.budget:
                reason = "budget"
                break
            if not remaining:
                reason = "exhausted"
                break
            if policy == "random":
                i = rng.randrange(len(remaining))
            else:
                beta = self.beta if policy == "active" else 0.0
                i = min(range(len(remaining)), key=lambda j: (score(q, remaining[j], beta)[0], remaining[j].name))
            action = remaining.pop(i)
            observation = observe(action.name)
            trace.append((action.name, observation))
            q = posterior(q, action, observation)
        return Result(tuple(q.tolist()), int(guess), reason, tuple(trace))
