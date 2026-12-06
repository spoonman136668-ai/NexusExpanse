"""Training-only Taylor salience and AdamW on selected native coordinates."""

from dataclasses import dataclass
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexus_expanse.core import NexusExpanseByteCore

MAX_ANCHOR_BYTES = 4 << 20


def validate_options(fraction, anchor_path, reinit):
    if not math.isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError("dead-wire fraction must be in [0, 1)")
    if bool(fraction) != (anchor_path is not None) or (reinit and not fraction):
        raise ValueError("dead-wire training requires both a positive fraction and an anchor file")


def read_anchor(path):
    with path.open("rb") as source:
        anchor = source.read(MAX_ANCHOR_BYTES + 1)
    if not 2 <= len(anchor) <= MAX_ANCHOR_BYTES:
        raise ValueError("dead-wire anchor must contain 2 bytes to 4 MiB")
    return anchor


def check_overlap(anchor, groups):
    windows = {anchor[i:i + 32] for i in range(len(anchor) - 31)}
    for raw in groups:
        if raw == anchor or (windows and any(raw[i:i + 32] in windows for i in range(len(raw) - 31))):
            raise ValueError("dead-wire anchor overlaps a training or evaluation stream")


def _projections(model):
    if not isinstance(model, NexusExpanseByteCore) or len(model.layers) < 2:
        raise ValueError("dead-wire recycling requires a native attention snapshot with at least two layers")
    start = model.boundary_upper_start if model.boundary_gate is not None else len(model.layers) // 2
    candidates = ("attn.in_proj_weight", "attn.out_proj.weight",
                  "ffn.fc1.weight", "ffn.fc2.weight",
                  "ffn.fc1.b1", "ffn.fc1.b2", "ffn.fc2.b1", "ffn.fc2.b2")
    return [(f"layers.{i}.{name}", parameter) for i in range(start, len(model.layers))
            for name, parameter in model.layers[i].named_parameters() if name in candidates]


def _anchor_backward(model, anchor):
    """One mean next-byte loss over all observed adjacent pairs, in FP32."""
    device = model.emb.weight.device
    context = model.max_seq_len
    was_training = model.training
    model.train()
    try:
        with torch.enable_grad(), torch.autocast(device.type, enabled=False):
            for offset in range(0, len(anchor) - 1, context):
                values = torch.tensor([list(anchor[offset:offset + context + 1])], device=device)
                logits = model.forward_neural(values[:, :-1])[0].float()
                loss = F.cross_entropy(logits.flatten(0, 1), values[:, 1:].flatten(), reduction="sum")
                (loss / (len(anchor) - 1)).backward()
    finally:
        model.train(was_training)


def _lowest(name, score, fraction):
    # Packed Q/K/V and Monarch factors contain several physical matrices.
    matrices = 3 if name.endswith(".attn.in_proj_weight") else score.shape[0] if score.ndim == 3 else 1
    flat = score.reshape(matrices, -1)
    count = math.floor(fraction * flat.shape[1])
    mask = torch.zeros_like(flat, dtype=torch.bool)
    if count:
        selected = flat.argsort(dim=1, stable=True)[:, :count]
        mask.scatter_(1, selected, True)
    return mask.reshape(score.shape)


@dataclass
class _Wire:
    name: str
    model_weight: nn.Parameter
    selected: torch.Tensor
    locked: torch.Tensor
    original_locked: torch.Tensor
    compact: nn.Parameter

    @torch.no_grad()
    def gather(self):
        self.compact.copy_(self.model_weight.detach().flatten().index_select(0, self.selected))

    @torch.no_grad()
    def scatter(self):
        self.model_weight.flatten().index_copy_(0, self.selected, self.compact)

    def gradient(self, grad):
        return grad.masked_fill(self.locked, 0)


class DeadWireAdamW(torch.optim.AdamW):
    """Update only compact trainable coordinates, including AdamW's decay."""

    def __init__(self, model, anchor, fraction, *, reinit=False, **adamw_options):
        if not 0 < fraction < 1 or type(anchor) is not bytes or not 2 <= len(anchor) <= MAX_ANCHOR_BYTES:
            raise ValueError("expected a positive dead-wire fraction and a bounded raw anchor")
        projections = _projections(model)
        model.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        for _, parameter in projections:
            parameter.requires_grad_(True)
        _anchor_backward(model, anchor)
        wires, handles = [], []
        fingerprint = hashlib.sha256()
        with torch.no_grad():
            for name, parameter in projections:
                if parameter.grad is None:
                    raise ValueError(f"anchor did not reach projection {name}")
                score = (parameter * parameter.grad).abs()
                if not bool(torch.isfinite(score).all()):
                    raise ValueError(f"nonfinite anchor salience in {name}")
                trainable = _lowest(name, score, fraction)
                selected = trainable.flatten().nonzero().flatten()
                parameter.grad = None
                if not selected.numel():
                    parameter.requires_grad_(False)
                    continue
                locked = ~trainable
                original_locked = parameter[locked].detach().cpu()
                compact = nn.Parameter(parameter.flatten().index_select(0, selected))
                wire = _Wire(name, parameter, selected, locked, original_locked, compact)
                wires.append(wire)
                fingerprint.update(name.encode() + b"\0" + trainable.cpu().numpy().tobytes())
        if not wires:
            raise ValueError("dead-wire fraction selects no trainable coordinates")
        super().__init__([wire.compact for wire in wires], **adamw_options)
        self.wires = wires
        self.mask_sha256 = fingerprint.hexdigest()
        for wire in self.wires:
            handles.append(wire.model_weight.register_hook(wire.gradient))
            if reinit:
                with torch.no_grad():
                    wire.compact.zero_()
                    wire.scatter()
        self.handles = handles

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for wire in self.wires:
            if set_to_none:
                wire.model_weight.grad = None
            elif wire.model_weight.grad is not None:
                wire.model_weight.grad.zero_()

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("dead-wire AdamW uses an explicit masked backward pass")
        for wire in self.wires:
            grad = wire.model_weight.grad
            wire.compact.grad = None if grad is None else grad.flatten().index_select(0, wire.selected)
        super().step()
        for wire in self.wires:
            wire.scatter()

    def state_dict(self):
        return dict(super().state_dict(), dead_wire_mask_sha256=self.mask_sha256)

    def load_state_dict(self, state_dict):
        if state_dict.get("dead_wire_mask_sha256") != self.mask_sha256:
            raise ValueError("dead-wire mask does not match the saved optimizer")
        super().load_state_dict({key: state_dict[key] for key in ("state", "param_groups")})
        self.integrity()
        for wire in self.wires:
            wire.gather()

    @torch.no_grad()
    def integrity(self):
        maximum = 0.0
        for wire in self.wires:
            current = wire.model_weight[wire.locked].detach().cpu()
            drift = float((current - wire.original_locked).abs().max()) if current.numel() else 0.0
            if not math.isfinite(drift) or drift != 0.0:
                raise ValueError(f"locked dead-wire weights changed in {wire.name}")
            maximum = max(maximum, drift)
        return dict(mask_sha256=self.mask_sha256, locked_max_abs_drift=maximum,
                    selected_weights=sum(wire.selected.numel() for wire in self.wires),
                    locked_weights=sum(wire.original_locked.numel() for wire in self.wires),
                    active_projection_tensors=len(self.wires))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.wires.clear()
