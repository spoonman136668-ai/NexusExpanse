"""Muon for hidden linear weights with AdamW for the rest of training."""

import math

import torch
from torch import nn

DEFAULT_MUON_LR = 0.02
DEFAULT_MUON_MOMENTUM = 0.95
WEIGHT_DECAY = 0.01


@torch.no_grad()
def newton_schulz5(matrix):
    """Approximate the polar factor in five FP32 quintic iterations."""
    if matrix.ndim != 2 or not matrix.numel():
        raise ValueError("Newton–Schulz requires a nonempty matrix")
    with torch.autocast(device_type=matrix.device.type, enabled=False):
        x = matrix.float()
        tall = x.shape[0] > x.shape[1]
        if tall:
            x = x.T
        # Scaling twice avoids overflow in the norm even for large finite inputs.
        x = x / x.abs().amax().clamp_min(torch.finfo(torch.float32).tiny)
        x = x / x.norm().clamp_min(1e-7)
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(5):
            gram = x @ x.T
            polynomial = torch.addmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.addmm(x, polynomial, x, beta=a)
        return x.T if tall else x


def partition(model, *, exclude_frozen=False):
    """Select hidden linear/attention matrices by module and parameter identity."""
    hidden = set()
    for module in model.modules():
        if isinstance(module, nn.Linear):
            hidden.add(module.weight)
        elif isinstance(module, nn.MultiheadAttention):
            hidden.update(param for name, param in module.named_parameters(recurse=False)
                          if name in ("in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight"))
    # Exclude the output head, including a head that shares the byte embedding.
    hidden.discard(getattr(getattr(model, "readout", None), "weight", None))
    hidden.discard(getattr(model, "readout_weight", None))
    hidden.difference_update(module.weight for module in model.modules() if isinstance(module, nn.Embedding))
    muon, adamw = [], []
    for param in model.parameters():
        if exclude_frozen and not param.requires_grad:
            continue
        (muon if param.ndim == 2 and param in hidden else adamw).append(param)
    return muon, adamw


class Muon(torch.optim.Optimizer):
    def __init__(self, params, *, lr=DEFAULT_MUON_LR, momentum=DEFAULT_MUON_MOMENTUM, weight_decay=WEIGHT_DECAY):
        if not math.isfinite(lr) or lr <= 0 or not 0 <= momentum < 1:
            raise ValueError("Muon requires a finite positive rate and momentum in [0, 1)")
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))
        for group in self.param_groups:
            for param in group["params"]:
                if param.ndim != 2 or param.dtype not in (torch.float32, torch.bfloat16):
                    raise ValueError("Muon requires 2D FP32 or BF16 weights")

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            decay = 1.0 - lr * group["weight_decay"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.layout != torch.strided:
                    raise ValueError("Muon requires dense gradients")
                grad = param.grad.float()
                state = self.state[param]
                if not state:
                    state.update(step=0, momentum_buffer=torch.zeros_like(grad))
                buffer = state["momentum_buffer"]
                buffer.lerp_(grad, 1.0 - momentum)
                direction = newton_schulz5(grad.lerp(buffer, momentum))
                rows, cols = param.shape
                scaled_rate = lr * math.sqrt(max(1.0, rows / cols))
                updated = param.float().mul_(decay).add_(direction, alpha=-scaled_rate)
                if param.dtype != torch.float32:
                    param.copy_(updated)
                state["step"] += 1

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Optimizer.load_state_dict casts tensor states to their parameter dtype.
        # Read BF16 parameters' momentum from the original FP32 checkpoint.
        for saved, group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            for saved_id, param in zip(saved["params"], group["params"], strict=True):
                if param.dtype == torch.bfloat16 and saved_id in state_dict["state"]:
                    buffer = state_dict["state"][saved_id]["momentum_buffer"]
                    self.state[param]["momentum_buffer"] = buffer.to(device=param.device, dtype=torch.float32, copy=True)


class MuonAdamW:
    """Train disjoint parameter sets and checkpoint each optimizer by name."""

    def __init__(self, model, *, lr, muon_lr, momentum, exclude_frozen=False):
        muon, adamw = partition(model, exclude_frozen=exclude_frozen)
        self.adamw = torch.optim.AdamW(adamw, lr=lr, weight_decay=WEIGHT_DECAY)
        self.muon = Muon(muon, lr=muon_lr, momentum=momentum)

    def zero_grad(self, *, set_to_none=True):
        self.adamw.zero_grad(set_to_none=set_to_none)
        self.muon.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.adamw.step()
        self.muon.step()

    def state_dict(self):
        return dict(adamw=self.adamw.state_dict(), muon=self.muon.state_dict())

    def load_state_dict(self, state):
        if set(state) != {"adamw", "muon"}:
            raise ValueError("expected a Muon and AdamW optimizer checkpoint")
        self.adamw.load_state_dict(state["adamw"])
        self.muon.load_state_dict(state["muon"])
