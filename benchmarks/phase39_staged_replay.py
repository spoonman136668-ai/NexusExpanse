"""Frozen Phase 39c staged replay qualification over synthetic histories."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.phase39_accuracy_first import qualify
from benchmarks.phase39_replay_fixtures import histories
from nexus_expanse.dream_replay import STAGED_TRACE_SCHEMA, canonical, sha

PRIOR = "525fbc85b2d889c0d947928cff49f04c8b32043c"
PROTOCOL = ROOT / "docs/PHASE39C_STAGED_REPLAY_PREREG.md"


def staged_histories(seed, source, snapshot):
    """Add simulated answer identities without moving Phase 39 scores or costs."""
    rows = histories(seed, source, snapshot)
    for row in rows:
        row.update(schema=STAGED_TRACE_SCHEMA, mode="reference")
        task = row["task_id"]
        for index, candidate in enumerate(row["candidates"]):
            sample = [task, row["temperature"], row["top_p"], index]
            wrong_bin = 1 + int(sha(canonical(sample))[:8], 16) % 8
            answer_bin = 0 if candidate["passed"] else wrong_bin
            answer = sha(canonical([task, "simulated-answer", answer_bin]))
            candidate.update(answer=answer if candidate["consistency"] == 1 and not candidate["loop"] else None,
                             checker_pass=None, raw_sha256=sha(canonical([sample, answer])))
    return rows


if __name__ == "__main__":
    sys.exit(qualify(prior=PRIOR, protocol=PROTOCOL, benchmark=Path(__file__), stage_histories=staged_histories))
