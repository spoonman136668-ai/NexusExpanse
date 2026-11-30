"""Frozen synthetic histories for the Phase 39 CPU gate; never native model evidence."""
import random

from nexus_expanse.dream_replay import TRACE_SCHEMA, canonical, sha


def histories(seed, source_sha, snapshot_sha, count=120):
    rng = random.Random(seed)
    rows = []
    for task in range(count):
        # Unique IDs, mixed easy and hard cases, imperfect process/loop indicators.
        key = sha(canonical([seed, task]))
        difficulty = rng.random()
        for temperature, top_p in ((0.7, 0.9), (1.0, 0.95)):
            candidates = []
            for index in range(16):
                chance = (0.82 if difficulty < 0.65 else 0.28) if index == 0 else (0.54 if index < 4 else 0.32)
                if index > 0 and temperature == 1.0:
                    chance += 0.06 if difficulty >= 0.65 else -0.04
                passed = rng.random() < chance
                consistent = rng.random() < (0.78 if passed else 0.34)
                loop = rng.random() < (0.08 if passed else 0.35)
                length = rng.randrange(12, 65) + 12 * int(loop)
                repetition = rng.randrange(0, 4) / 10 if not loop else rng.randrange(4, 10) / 10
                # Confidence is imperfect and correlated with length, not a gold label.
                lp = -(rng.uniform(0.4, 1.6) + (0.12 if not passed else 0)) * length
                candidates.append(dict(logprob=lp, bytes=length, consistency=1 if consistent else -1,
                                       loop=loop, repetition=repetition, passed=passed))
            index = max(range(len(candidates)), key=lambda i: (candidates[i]["passed"], candidates[i]["logprob"]))
            rows.append(dict(schema=TRACE_SCHEMA, trace_kind="synthetic_fixture", task_id=key,
                             source_sha=source_sha, snapshot_sha256=snapshot_sha,
                             context_sha256=sha(canonical([seed, task, "fixed-context"])),
                             temperature=temperature, top_p=top_p, baseline_index=index, candidates=candidates))
    return rows
