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
    """FP32 parameter averages with legacy ramp or delayed, constant-decay anchoring."""

    def __init__(self, model, decay, *, start_step=None):
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        if start_step is not None and (type(start_step) is not int or start_step < 0):
            raise ValueError("EMA start step must be a nonnegative integer")
        self.start_step = start_step
        self.decay = decay
        self.steps = 0
        self.params = {name: param for name, param in model.named_parameters() if param.requires_grad and param.is_floating_point()}
        self.shadow = ({name: param.detach().float().clone() for name, param in self.params.items()}
                       if start_step is None else {})

    @torch.no_grad()
    def update(self):
        self.steps += 1
        if self.start_step is not None:
            if self.steps < self.start_step:
                return
            if not self.shadow:
                self.shadow = {name: param.detach().float().clone() for name, param in self.params.items()}
                return
            torch._foreach_mul_(list(self.shadow.values()), self.decay)
            torch._foreach_add_(list(self.shadow.values()),
                                [param.detach().float() for param in self.params.values()], alpha=1 - self.decay)
            return
        decay = min(self.decay, (self.steps - 1) / (self.steps + 9))
        torch._foreach_lerp_(list(self.shadow.values()),
                             [param.detach().float() for param in self.params.values()], 1 - decay)

    def state_dict(self):
        state = dict(steps=self.steps, shadow=self.shadow)
        if self.start_step is not None:
            state.update(start_step=self.start_step, decay=self.decay)
        return state

    @torch.no_grad()
    def load_state_dict(self, state, expected_steps):
        if state["steps"] != expected_steps:
            raise ValueError("EMA checkpoint does not match the epoch cursor")
        saved_start = state.get("start_step")
        if saved_start != self.start_step or (saved_start is not None and state.get("decay") != self.decay):
            raise ValueError("EMA checkpoint does not match its averaging schedule")
        active = self.start_step is None or expected_steps >= max(1, self.start_step)
        names = self.params.keys() if active else set()
        if state["shadow"].keys() != names:
            raise ValueError("EMA checkpoint shadow does not match its start step")
        restored = {}
        for name, saved in state["shadow"].items():
            param = self.params[name]
            if saved.shape != param.shape or saved.dtype != torch.float32 or not saved.isfinite().all():
                raise ValueError("invalid EMA shadow")
            restored[name] = saved.to(device=param.device, copy=True)
        self.shadow = restored
        self.steps = expected_steps

    @torch.no_grad()
    def apply(self):
        for name, averaged in self.shadow.items():
            self.params[name].copy_(averaged)
