"""Training-only WSD rates and exponential parameter averages."""

import math

import torch


def validate_wsd(warmup, decay, minimum):
    if not (0 <= warmup < 1 and 0 < decay <= 1 and warmup + decay <= 1 and 0 <= minimum <= 1):
        raise ValueError("invalid WSD fractions or minimum LR ratio")


def wsd_multiplier(step, total, warmup, decay, minimum):
    """Use floor-rounded warmup and decay lengths and a cosine cooldown."""
    if total == 1:
        return minimum
    up = min(total - 1, max(int(warmup > 0), int(total * warmup)))
    down = min(total - up, max(1, int(total * decay)))
    if step <= up:
        return step / up
    if step <= total - down:
        return 1.0
    progress = (step - (total - down)) / down
    return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2


class ParameterEMA:
    """FP32 shadows with a deterministic decay ramp on optimizer updates."""

    def __init__(self, model, decay):
        self.decay = decay
        self.steps = 0
        self.params = {name: param for name, param in model.named_parameters() if param.requires_grad}
        self.shadow = {name: param.detach().float().clone() for name, param in self.params.items()}

    @torch.no_grad()
    def update(self):
        self.steps += 1
        decay = min(self.decay, (self.steps - 1) / (self.steps + 9))
        torch._foreach_lerp_(list(self.shadow.values()),
                             [param.detach().float() for param in self.params.values()], 1 - decay)

    def state_dict(self):
        return dict(steps=self.steps, shadow=self.shadow)

    @torch.no_grad()
    def load_state_dict(self, state, expected_steps):
        if state["steps"] != expected_steps or state["shadow"].keys() != self.shadow.keys():
            raise ValueError("EMA checkpoint does not match the epoch cursor")
        for name, averaged in self.shadow.items():
            saved = state["shadow"][name]
            if saved.shape != averaged.shape or saved.dtype != averaged.dtype or not saved.isfinite().all():
                raise ValueError("invalid EMA shadow")
            averaged.copy_(saved)
        self.steps = expected_steps

    @torch.no_grad()
    def apply(self):
        for name, param in self.params.items():
            param.copy_(self.shadow[name])
