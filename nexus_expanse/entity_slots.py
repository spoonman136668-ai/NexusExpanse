"""Causal entity binding with lane-owned state and inspectable relationship reads."""

import math

import torch
from torch import nn
from torch.nn import functional as F

SLOT_COUNTS = (0, 4, 8, 16)


class EntitySlotBinding(nn.Module):
    """Each byte competes for slots, writes a gated value and reads a pairwise update."""

    def __init__(self, dim, count):
        super().__init__()
        if type(count) is not int or count not in SLOT_COUNTS[1:]:
            raise ValueError("entity slot count must be 4, 8 or 16")
        self.count = count
        self.width = min(dim, 16)
        self.keys = nn.Embedding(256, self.width)
        self.values = nn.Embedding(256, self.width)
        self.gates = nn.Embedding(256, 3)
        self.centroids = nn.Parameter(torch.randn(count, self.width) / math.sqrt(self.width))
        self.readout = nn.Linear(self.width, dim, bias=False)
        nn.init.zeros_(self.readout.weight)
        with torch.no_grad():
            self.gates.weight[:, 0].fill_(-1.5)
            self.gates.weight[:, 1].fill_(-1.0)
            self.gates.weight[:, 2].fill_(-2.0)
        self.register_buffer("diagonal", torch.eye(count, dtype=torch.bool), persistent=False)

    def initial(self, batch=1):
        state = self.centroids.new_zeros((batch, self.count, self.width))
        route = self.centroids.new_full((batch, self.count), 1.0 / self.count)
        return state, route

    def step(self, byte, state, *, inspect=False):
        values, previous = state
        query = F.normalize(self.keys(byte), dim=-1)
        gates = self.gates(byte).sigmoid()
        prototypes = F.normalize(self.centroids[None] + 0.125 * values, dim=-1)
        scores = (prototypes * query[:, None]).sum(-1) * 5.0
        fresh = scores.softmax(dim=-1)
        bind = torch.lerp(fresh, previous, gates[:, 1:2])
        write = gates[:, :1] * bind
        updated = torch.lerp(values, self.values(byte)[:, None], write[..., None])
        directions = F.normalize(updated, dim=-1)
        pairs = (directions[:, :, None, :] * directions[:, None, :, :]).sum(-1)
        relation = (pairs * 2.0).masked_fill(self.diagonal, -torch.inf).softmax(dim=-1)
        message = (relation[..., None] * updated[:, None]).sum(dim=2)
        # A small learned exchange keeps the own-slot update dominant.
        updated = torch.lerp(updated, message, 0.05 * gates[:, 2:3, None] * bind[..., None])
        read = (updated * bind[..., None]).sum(dim=1)
        # Every row uses the same reduction regardless of lane count or prefix length.
        context = (self.readout.weight[None] * read[:, None]).sum(dim=-1)
        next_state = (updated, bind)
        if inspect:
            return context, next_state, (bind, write, relation)
        return context, next_state

    def forward(self, tokens, state=None):
        state = self.initial(len(tokens)) if state is None else state
        rows = []
        for byte in tokens.unbind(dim=1):
            context, state = self.step(byte, state)
            rows.append(context)
        return torch.stack(rows, dim=1), state

    def validate_state(self, state):
        if not isinstance(state, (tuple, list)) or len(state) != 2:
            raise ValueError("invalid entity slot state")
        for row, expected in zip(state, self.initial(), strict=True):
            if (type(row) is not torch.Tensor or row.dtype != expected.dtype or row.shape != expected.shape
                    or row.layout != torch.strided or not torch.isfinite(row).all()):
                raise ValueError("invalid entity slot state tensors")
        if (state[1] < 0).any() or not torch.allclose(state[1].sum(-1), state[1].new_ones(1)):
            raise ValueError("invalid entity slot binding probabilities")
        return tuple(row.to(self.centroids.device) for row in state)


def _span(prompt, end, width=16):
    start = max(0, end - width + 1)
    raw = prompt[start:end + 1]
    preview = "".join(char if char.isprintable() else f"\\u{{{ord(char):x}}}" for char in raw.decode("utf-8", "replace"))
    return dict(start=start, end=end + 1, hex=raw.hex(), preview=preview)


@torch.inference_mode()
def inspect_slots(binder, state, prompt):
    if type(prompt) is not bytes or not prompt:
        raise ValueError("slot inspection requires raw prompt bytes")
    bindings, writes, contents = [], [], []
    for byte in prompt:
        token = torch.tensor([byte], device=binder.centroids.device)
        _, state, (binding, write, relation) = binder.step(token, state, inspect=True)
        bindings.append(binding[0])
        writes.append(write[0])
        contents.append(state[0][0])
    scores, strengths, memories = map(torch.stack, (bindings, writes, contents))
    winners = scores.argmax(dim=-1)
    per_slot = []
    for slot in range(binder.count):
        peak = int(scores[:, slot].argmax())
        initial = memories[peak, slot].double()
        persistence = []
        for horizon in (8, 32, 128):
            end = min(len(prompt) - 1, peak + horizon)
            if end == peak or (persistence and persistence[-1]["offset"] == end):
                continue
            later = memories[end, slot].double()
            persistence.append(dict(offset=end, intervening_bytes=end - peak,
                                    cosine=float(F.cosine_similarity(initial, later, dim=0)),
                                    change_l2=float((later - initial).norm())))
        per_slot.append(dict(slot=slot, winning_bytes=int((winners == slot).sum()),
                             write_mass=float(strengths[:, slot].sum()), peak_binding=float(scores[peak, slot]),
                             write_at_peak=float(strengths[peak, slot]), peak_span=_span(prompt, peak),
                             persistence=persistence))
    weights = relation[0].tolist()
    edges = sorted(((-weights[i][j], i, j) for i in range(binder.count) for j in range(binder.count) if i != j))
    return dict(entity_slots=binder.count, active_slots=len(torch.unique(winners)), observed_bytes=len(prompt),
                binding_winners=winners.tolist(), slots=per_slot,
                relationship_weights=weights,
                top_relationships=[dict(source=i, target=j, weight=-negative) for negative, i, j in edges[:8]])
