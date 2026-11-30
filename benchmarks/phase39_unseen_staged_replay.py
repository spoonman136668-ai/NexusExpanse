"""Phase 39d qualification against the runnable full-budget policy."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.phase39_accuracy_first import qualify
from benchmarks.phase39_staged_replay import staged_histories

PRIOR = "3225c8d50feb9fef8dee733347ff9d123e2b5027"
PROTOCOL = ROOT / "docs/PHASE39D_UNSEEN_STAGED_REPLAY_PREREG.md"
SEEDS = (5101, 5102, 5103, 5104, 5105)


def criteria(heldout):
    default, policy = heldout["default"], heldout["policy"]
    return dict(accuracy_preserved=policy["passed"] >= default["passed"],
                byte_reduction=4 * policy["decoded_bytes"] <= 3 * default["decoded_bytes"],
                efficiency_win=(policy["passed"] * default["decoded_bytes"]
                                > default["passed"] * policy["decoded_bytes"]))


if __name__ == "__main__":
    sys.exit(qualify(prior=PRIOR, protocol=PROTOCOL, benchmark=Path(__file__), stage_histories=staged_histories,
                     seeds=SEEDS, score=criteria, use_runnable_baseline=True, parity_all_seeds=True,
                     staged_fixture_adapter=ROOT / "benchmarks/phase39_staged_replay.py"))
