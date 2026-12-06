"""Training-only corruption with the current byte model's causal proposals."""

from dataclasses import dataclass
import math
import random

import torch

from nexus_expanse.boundary_compute import STRUCTURAL


RECOVERY_BYTES = 12


@dataclass(frozen=True)
class NearMissSchedule:
    probability: float = 0.0
    slip_rate: float = .05
    seed: int = 0

    def __post_init__(self):
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in (self.probability, self.slip_rate)):
            raise ValueError("near-miss recovery probability and slip rate must be finite and in [0, 1]")

    def for_step(self, index):
        if not self.probability or not self.slip_rate:
            return None
        rng = random.Random(f"phase83:{self.seed}:{index}")
        return rng if rng.random() < self.probability else None


def eligible_positions(row, valid_targets):
    """A slip needs an observed predecessor and a full clean recovery window."""
    return (position for position in range(1, valid_targets - RECOVERY_BYTES + 1)
            if row[position] in STRUCTURAL)


def best_wrong(logits, truth):
    """Take the highest scoring byte other than the clean target, with stable low-byte ties."""
    wrong = logits.clone()
    wrong.scatter_(-1, truth.unsqueeze(-1), -torch.inf)
    return wrong.argmax(dim=-1)


@torch.no_grad()
def inject_slips(model, batch, keep, rate, rng):
    """Return corrupted inputs and a scoring mask while leaving all labels intact."""
    inputs = batch[:, :-1]
    if not rate:
        return inputs, keep, 0
    selected_lanes, selected_positions = [], []
    for lane, (row, valid) in enumerate(zip(inputs.tolist(), keep.sum(dim=1).tolist(), strict=True)):
        next_position = 1
        for position in eligible_positions(row, valid):
            if rng.random() < rate and position >= next_position:
                selected_lanes.append(lane)
                selected_positions.append(position)
                # The next slip's masked incoming label must not overlap this recovery window.
                next_position = position + RECOVERY_BYTES + 1
    if not selected_positions:
        return inputs, keep, 0

    device = batch.device
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        logits = model.forward_neural(inputs)[0]
    lanes = torch.tensor(selected_lanes, device=device)
    positions = torch.tensor(selected_positions, device=device)
    replacement = best_wrong(logits[lanes, positions - 1], inputs[lanes, positions])
    corrupted, score = inputs.clone(), keep.clone()
    corrupted[lanes, positions] = replacement
    score[lanes, positions - 1] = False
    return corrupted, score, len(selected_positions)
