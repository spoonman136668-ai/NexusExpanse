"""Training-only variance and covariance terms for causal byte features."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class VICReg:
    weight: float = 0.0
    var_weight: float = 1.0
    cov_weight: float = 0.04

    def __post_init__(self):
        if any(not math.isfinite(value) or value < 0 for value in (self.weight, self.var_weight, self.cov_weight)):
            raise ValueError("VICReg weights must be finite and nonnegative")

    def penalty(self, hidden, keep):
        # Training can use BF16, but covariance reductions use FP32 throughout.
        with torch.autocast(hidden.device.type, enabled=False):
            features = hidden[keep].float()
            centered = features - features.mean(dim=0)
            covariance = (centered.T @ centered) / max(1, len(features) - 1)
            std = (covariance.diagonal() + 1e-4).sqrt()
            variance_loss = F.relu(1.0 - std).mean()
            covariance_loss = covariance.triu(1).square().sum() * (2.0 / features.shape[1])
            return self.weight * (self.var_weight * variance_loss + self.cov_weight * covariance_loss)


def forward_with_pre_norm(model, tokens):
    """Capture the residual before the final layer norm for this forward only."""
    activations = []

    def capture(module, inputs):
        activations.append(inputs[0])

    with model.out_norm.register_forward_pre_hook(capture):
        outputs = model.forward_neural(tokens)
    if getattr(model, "cdfwm", None) is not None and len(activations) == tokens.shape[1]:
        return outputs, torch.stack(activations, dim=1)
    if len(activations) != 1 or activations[0].shape[:2] != tokens.shape:
        raise ValueError("expected one full pre-norm activation tensor")
    return outputs, activations[0]
