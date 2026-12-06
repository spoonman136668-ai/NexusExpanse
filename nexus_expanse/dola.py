"""Reference-blind next-byte contrast over a native intermediate residual."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class DoLa:
    layer: int
    alpha: float
    plausibility: float

    def __post_init__(self):
        if type(self.layer) is not int or self.layer < -1:
            raise ValueError("DoLa layer must be -1 or a nonnegative index")
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("DoLa alpha must be finite and nonnegative")
        if not math.isfinite(self.plausibility) or not 0 < self.plausibility <= 1:
            raise ValueError("DoLa plausibility must be in (0, 1]")

    def validate(self, model):
        if self.layer >= len(model.layers) - 1:
            raise ValueError("DoLa requires a layer before the final attention layer")

    def contrast(self, deep, shallow):
        return self.contrast_log_probs(deep, shallow.float().log_softmax(dim=-1))

    def contrast_log_probs(self, deep, shallow):
        deep = deep.float().log_softmax(dim=-1)
        plausible = deep >= deep.amax(dim=-1, keepdim=True) + math.log(self.plausibility)
        score = deep - self.alpha * shallow
        return torch.where(plausible, score, -torch.inf)

    def shallow_log_probs(self, model, shallow):
        return F.linear(model.out_norm(shallow), model.readout_weight).float().log_softmax(dim=-1)

    def readout(self, model, deep, shallow):
        earlier = F.linear(model.out_norm(shallow), model.readout_weight)
        return self.contrast(deep, earlier)


def options(layer=-1, alpha=0.5, plausibility=0.1):
    config = DoLa(layer, alpha, plausibility)
    return {} if config.layer == -1 else dict(dola_layer=layer, dola_alpha=alpha, dola_plausibility=plausibility)
