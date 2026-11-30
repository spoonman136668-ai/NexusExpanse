"""Reference-blind decisions shared by replay simulation and live waves."""
from itertools import product
import math

CHECKERS = frozenset({"arithmetic", "python_fn", "ifeval_constraints", "logic_csp", "table_lookup"})
SIGNALS = ("logprob", "answer", "checker_pass")
CONFIG = {"K", "temperature", "top_p", "waves", "min_agree", "consensus_share"}


def policy(profile, waves, *, min_agree=2, consensus_share=0.75):
    return dict(K=waves[-1], temperature=profile[0], top_p=profile[1], waves=list(waves),
                min_agree=min_agree, consensus_share=consensus_share)


def schedule_grid(profile, maximum):
    yield policy(profile, [maximum])
    schedules = ([1, 2, 4, 8], [2, 4, 8], [1, 3, 8])
    for prefix in schedules:
        waves = [*(k for k in prefix if k < maximum), maximum]
        if len(waves) > 1:
            for agree, share in product((2, 3), (0.67, 0.85, 1.0)):
                yield policy(profile, waves, min_agree=agree, consensus_share=share)


def decision(signals, config, *, exhausted):
    """Return the selected index, or None while another wave is needed."""
    if any(set(item) != set(SIGNALS) for item in signals):
        raise ValueError("staged selection requires reference-blind signals")
    logprob = lambda i: signals[i]["logprob"]
    best = max(range(len(signals)), key=logprob)
    if signals[0]["checker_pass"] is not None:
        passing = [i for i, item in enumerate(signals) if item["checker_pass"]]
        return max(passing, key=logprob) if passing else best if exhausted else None
    groups = {}
    for index, item in enumerate(signals):
        if item["answer"] is not None:
            groups.setdefault(item["answer"], []).append(index)
    if not groups:
        return best if exhausted else None
    peak = max(logprob(i) for group in groups.values() for i in group)
    weights = [sum(math.exp(logprob(i) - peak) for i in group) for group in groups.values()]
    winner = max(range(len(weights)), key=weights.__getitem__)
    group = list(groups.values())[winner]
    if exhausted or (len(group) >= config["min_agree"]
                     and weights[winner] >= config["consensus_share"] * sum(weights)):
        return max(group, key=logprob)
    return None


def replay(candidates, config):
    if len(candidates) < config["K"]:
        raise ValueError("replay lacks the complete frozen candidate prefix")
    signals = [{key: candidate[key] for key in SIGNALS} for candidate in candidates[:config["K"]]]
    for end in config["waves"]:
        index = decision(signals[:end], config, exhausted=end == config["K"])
        if index is not None:
            return index, end
