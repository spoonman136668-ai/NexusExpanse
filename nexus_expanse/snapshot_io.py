"""Reading and exactness checks for native unified snapshots."""

import hashlib

from benchmarks.unified_checks import exactness
from nexus_expanse.jepa import state_hash
from nexus_expanse.unified import NexusExpanseUnified


def read_snapshot(path, limit, expected=None):
    with path.open("rb") as src:
        raw = src.read(limit + 1)
    if not 0 < len(raw) <= limit:
        raise ValueError("snapshot is empty or exceeds its size limit")
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected.lower():
        raise ValueError("snapshot SHA-256 mismatch")
    return raw


def snapshot_checks(model, *, snapshot_quant=None):
    if snapshot_quant is None:
        snapshot_quant = model.snapshot_quant
    original = model.snapshot(snapshot_quant=snapshot_quant)
    restored = NexusExpanseUnified.restore(original)
    if snapshot_quant != "fp32" and snapshot_quant != model.snapshot_quant:
        # Check the weights actually delivered by a lossy export, including
        # whether its dequantized state survives a second pack and restore.
        model = restored
        restored = NexusExpanseUnified.restore(model.snapshot(snapshot_quant=snapshot_quant))
    # Exercise the actual saved cursor before resetting for the prefix check.
    round_trip = 0.
    for byte in b"\x1fnexus\x00":
        a = model.step(byte, adapt=False).mixed
        b = restored.step(byte, adapt=False).mixed
        round_trip = max(round_trip, (a - b).abs().max().item())
    state_equal = all((
        state_hash(model.backbone) == state_hash(restored.backbone),
        model.episodic.snapshot(max_bytes=model.MEMORY_BUDGET) ==
        restored.episodic.snapshot(max_bytes=restored.MEMORY_BUDGET),
        model.reasoning.snapshot() == restored.reasoning.snapshot(),
        (model.arbitrator.updates, model.arbitrator.share, model.arbitrator.weight(0.)) ==
        (restored.arbitrator.updates, restored.arbitrator.share, restored.arbitrator.weight(0.)),
    ))
    model.reset_context()
    restored.reset_context()
    window = bytes(range(min(model.max_seq_len, 32)))
    parity = exactness(model, restored, window)
    if not state_equal or round_trip != 0. or any(v != 0. for v in parity.values()):
        raise ValueError(f"unified runtime parity failed: {parity}")
    return original, dict(snapshot_quant=snapshot_quant, parity=parity,
                          round_trip_probabilities=round_trip, exact_state=state_equal)
