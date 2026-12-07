"""Phase 108: standalone causal register adapter; PyTorch only."""
import torch
from torch import nn


class NeuralRegisterBank(nn.Module):
    """One bank per stream. State is external; attention and its KV are untouched."""
    def __init__(self, d_model=768, registers=8, d_reg=64):
        super().__init__()
        if min(d_model, registers, d_reg) <= 0:
            raise ValueError("dimensions must be positive")
        self.d_model, self.registers, self.d_reg = d_model, registers, d_reg
        self.query = nn.Linear(d_model, d_reg)
        self.address = nn.Linear(d_model, registers)
        self.gate = nn.Linear(d_model, registers)
        self.value = nn.Linear(d_model, d_reg)
        self.out = nn.Linear(d_reg, d_model, bias=False)
        nn.init.zeros_(self.out.weight)

    def initial_state(self, h):
        return h.new_zeros(h.shape[0], self.registers, self.d_reg)

    def step(self, h, state=None, *, enabled=True, active=None):
        if not enabled:
            return h, state
        if h.ndim != 2 or h.shape[-1] != self.d_model:
            raise ValueError("expected [batch, d_model]")
        if state is None:
            state = self.initial_state(h)
        if (state.shape != (h.shape[0], self.registers, self.d_reg)
                or state.dtype != h.dtype or state.device != h.device):
            raise ValueError("invalid register state")
        # Read previous state; write from original current hidden, not readout.
        q = self.query(h).to(h.dtype)
        scores = (state * q[:, None, :]).sum(-1) * self.d_reg ** -0.5
        read = (scores.softmax(-1)[..., None] * state).sum(1)
        y = h + self.out(read).to(h.dtype)
        alpha = (self.address(h).softmax(-1) * self.gate(h).sigmoid()).to(h.dtype)[..., None]
        v = self.value(h).to(h.dtype)[:, None, :]
        updated = (1 - alpha) * state + alpha * v
        if active is not None:
            if active.shape != (h.shape[0],) or active.dtype != torch.bool or active.device != h.device:
                raise ValueError("active must be a same-device boolean [batch] mask")
            y = torch.where(active[:, None], y, h)
            updated = torch.where(active[:, None, None], updated, state)
        return y, updated

    def forward(self, h, state=None, *, enabled=True, active=None):
        if not enabled:
            return h, state
        if h.ndim != 3 or h.shape[-1] != self.d_model:
            raise ValueError("expected [batch, time, d_model]")
        if active is not None and (active.shape != h.shape[:2] or active.dtype != torch.bool or active.device != h.device):
            raise ValueError("invalid boundary mask")
        if state is None:
            state = self.initial_state(h)
        outputs = []
        for t in range(h.shape[1]):
            y, state = self.step(h[:, t], state, active=None if active is None else active[:, t])
            outputs.append(y)
        return (torch.stack(outputs, 1) if outputs else h), state


@torch.no_grad()
def pack_int8(module):
    """Reference symmetric per-tensor INT8 weights + FP32 scales (not a runtime kernel)."""
    packed = {}
    for name, weight in module.state_dict().items():
        f = weight.detach().cpu().float()
        if not torch.isfinite(f).all():
            raise ValueError("nonfinite weight")
        scale = f.abs().amax() / 127
        if scale == 0:
            scale = torch.ones_like(scale)
        q = (f / scale).round().clamp(-127, 127).to(torch.int8)
        packed[name] = {"q": q, "scale": scale}
    return packed


@torch.no_grad()
def unpack_int8(module, packed):
    module.load_state_dict({k: p["q"].float() * p["scale"] for k, p in packed.items()}, strict=True)
    return module
