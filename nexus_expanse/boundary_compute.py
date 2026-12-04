"""Causal byte-local and compact boundary attention."""

from collections import deque

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

STRUCTURAL = frozenset(b" \n\t\r.,;:()[]{}=+-*/<>")
BOUNDARY_MODES = ("structural",)


def lower_swa_mask(length, window, sinks, device=None):
    """MHA-style exclusion mask: causal union of initial sinks and W bytes."""
    query = torch.arange(length, device=device)[:, None]
    key = torch.arange(length, device=device)[None, :]
    return (key > query) | ((key >= sinks) & (key < query - window + 1))


def boundary_mask(tokens, stride_cap):
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    # Work directly on byte IDs. A mask on 256 entries is shared by all lanes.
    delimiters = torch.zeros(256, dtype=torch.bool, device=tokens.device)
    delimiters[list(sorted(STRUCTURAL))] = True
    structural = delimiters[tokens] | (positions == 0)
    recent = torch.where(structural, positions, 0).cummax(dim=1).values
    return (positions - recent).remainder(stride_cap) == 0


def training_forward(model, tokens, targets):
    hidden, mask = model._backbone_inputs(tokens)
    skips, aux = [], hidden.new_zeros(())
    start = model.boundary_upper_start
    if model.lower_swa_window:
        mask = lower_swa_mask(tokens.shape[1], model.lower_swa_window,
                              model.lower_swa_sinks, tokens.device)

    def advance(layer, x, attention_mask, labels=None):
        args = (x, attention_mask, model.out_norm, model.readout_weight, labels, x.shape[1])
        return checkpoint(layer, *args, use_reentrant=False) if model.grad_checkpoint else layer(*args)

    for layer in model.layers[:start]:
        hidden, loss, skipped = advance(layer, hidden, mask, targets)
        aux = aux + loss
        skips.append(skipped)
    boundaries = boundary_mask(tokens, model.boundary_stride_cap)
    counts = boundaries.cumsum(dim=1) - 1
    rows, positions = boundaries.nonzero(as_tuple=True)
    ranks = counts[rows, positions]
    width = int(counts[:, -1].max()) + 1
    upper = hidden.new_zeros(hidden.shape[0], width, model.dim)
    upper[rows, ranks] = hidden[rows, positions]
    # Padding is a trailing suffix in every row. The causal mask excludes it
    # for each real boundary, while padded queries retain valid attention.
    upper_mask = None if model.use_sdpa else torch.ones(
        width, width, dtype=torch.bool, device=tokens.device,
    ).triu(1)
    for layer in model.layers[start:]:
        upper, _, skipped = advance(layer, upper, upper_mask)
        skips.append(skipped)
    carried = upper.gather(1, counts.unsqueeze(-1).expand(-1, -1, model.dim))
    output = model.out_norm(hidden + model.boundary_gate.tanh() * carried)
    return F.linear(output, model.readout_weight), output, aux / len(model.layers), skips


class BoundaryKVCache:
    """Exact per-byte cache shared by full evaluation and both KV options.

    Lower layers allocate a fixed byte window. Upper layers store one key and
    value per observed boundary, with no reserved slots for skipped bytes.
    """

    probe = None
    batched = False
    kv_evict_stride = 1

    def __init__(self, model, *, batched=False, kv_evict_stride=1, fast_kv_cache=False,
                 fast_bf16_decode=False):
        from nexus_expanse.kv_cache import _bf16_model

        if type(kv_evict_stride) is not int or kv_evict_stride != 1:
            raise ValueError("boundary compute uses single-byte rolling eviction")
        if fast_bf16_decode and model.emb.weight.dtype == torch.float32:
            model = _bf16_model(model, model.emb.weight.device)
        if model.training:
            raise ValueError("boundary cache requires an evaluation model")
        self.model = model
        self.device = model.emb.weight.device
        self.limit = model.max_seq_len
        self.window = model.lower_swa_window
        self.sinks = model.lower_swa_sinks
        self.lower_capacity = self.sinks + self.window if self.window else self.limit
        self.reset()

    def reset(self):
        self.position = 0
        self.upper_hidden = None
        self.last_boundary = 0
        self.boundary_positions = deque()
        self.kv = []
        for index, layer in enumerate(self.model.layers):
            slots = self.lower_capacity if index < self.model.boundary_upper_start else 0
            heads = layer.attn.num_heads
            shape = (1, heads, slots, self.model.dim // heads)
            weight = self.model.emb.weight
            allocate = weight.new_zeros if self.window else weight.new_empty
            self.kv.append((allocate(shape), allocate(shape)))

    @property
    def tensor_bytes(self):
        cache_bytes = sum(t.numel() * t.element_size() for pair in self.kv for t in pair)
        return cache_bytes + (0 if self.upper_hidden is None else self.upper_hidden.nbytes)

    @property
    def upper_slots(self):
        return tuple(pair[0].shape[2] for pair in self.kv[self.model.boundary_upper_start:])

    @property
    def lower_slots(self):
        return tuple(pair[0].shape[2] for pair in self.kv[:self.model.boundary_upper_start])

    def _layer(self, index, layer, hidden, slot):
        attention = layer.attn
        packed = F.linear(layer.attn_norm(hidden), attention.in_proj_weight, attention.in_proj_bias)
        q, k, v = packed.unflatten(-1, (3, attention.num_heads, -1)).unsqueeze(3).unbind(1)
        keys, values = self.kv[index]
        if index < self.model.boundary_upper_start:
            if self.window:
                slot = min(self.position, self.lower_capacity - 1)
                if self.position >= self.lower_capacity:
                    # Chronological order, pinned sinks, no duplicate overlap slots.
                    for tensor in (keys, values):
                        tensor[:, :, self.sinks:-1].copy_(tensor[:, :, self.sinks + 1:].clone())
            keys[:, :, slot:slot + 1].copy_(k)
            values[:, :, slot:slot + 1].copy_(v)
            resident = min(self.position + 1, self.lower_capacity)
            keys, values = keys[:, :, :resident], values[:, :, :resident]
        else:
            keys = torch.cat((keys, k), dim=2)
            values = torch.cat((values, v), dim=2)
            self.kv[index] = (keys, values)
        attended = F.scaled_dot_product_attention(q, keys, values).reshape(1, -1)
        hidden = hidden + attention.out_proj(attended)
        ffn = layer.ffn
        normalized = layer.ffn_norm(hidden)
        if not ffn.enable_skip or bool((ffn.gate_scores(normalized) >= ffn.tau_eval).item()):
            hidden = hidden + ffn.fc2(F.silu(ffn.fc1(normalized)))
        return hidden

    def _step(self, byte):
        model = self.model
        pos = self.position
        slot = pos % self.limit
        if not self.window and self.boundary_positions and pos - self.boundary_positions[0] >= self.limit:
            self.boundary_positions.popleft()
            for index in range(model.boundary_upper_start, len(model.layers)):
                keys, values = self.kv[index]
                self.kv[index] = (keys[:, :, 1:].clone(), values[:, :, 1:].clone())
        lower = (model.emb.weight[byte] + model.pos_emb.weight[slot])[None]
        for index in range(model.boundary_upper_start):
            lower = self._layer(index, model.layers[index], lower, slot)
        if pos == 0 or byte in STRUCTURAL or pos - self.last_boundary == model.boundary_stride_cap:
            upper = lower
            for index in range(model.boundary_upper_start, len(model.layers)):
                upper = self._layer(index, model.layers[index], upper, slot)
            self.upper_hidden = upper
            self.last_boundary = pos
            self.boundary_positions.append(pos)
        hidden = model.out_norm(lower + model.boundary_gate.tanh() * self.upper_hidden)
        self.position += 1
        return F.linear(hidden, model.readout_weight)[0], hidden[0]

    @torch.inference_mode()
    def _observe(self, byte):
        if self.probe is not None:
            raise ValueError("boundary decoding does not support layer intervention probes")
        if type(byte) is not int or not 0 <= byte <= 255:
            raise ValueError("expected raw byte")
        return self._step(byte)

    def append(self, byte):
        return self._observe(byte)[0]

    @torch.inference_mode()
    def rebuild(self, events):
        if not events:
            raise ValueError("expected a nonempty cache window")
        self.reset()
        for byte in events:
            logits, _ = self._observe(byte)
        return logits

    def cursor(self):
        # Before any eviction the ordinary reader events reconstruct the cache.
        if self.position <= self.limit:
            return None
        return (self.position, self.last_boundary, tuple(self.boundary_positions), self.upper_hidden.cpu(),
                tuple(tuple(t.cpu() for t in pair) for pair in self.kv))

    @torch.inference_mode()
    def restore_cursor(self, cursor, event_count):
        position, last_boundary, positions, carried, kv = cursor
        if (type(position) is not int or position <= self.limit or event_count != self.limit
                or type(last_boundary) is not int or not 0 <= last_boundary < position
                or position - last_boundary > self.model.boundary_stride_cap
                or any(type(slot) is not int or not (0 if self.window else position - self.limit) <= slot < position
                       for slot in positions)
                or tuple(sorted(set(positions))) != positions
                or (positions and positions[-1] != last_boundary)
                or (not positions and last_boundary >= position - self.limit)):
            raise ValueError("invalid boundary cursor positions")
        weight = self.model.emb.weight

        def restored(tensor, shape):
            if (tensor.shape != shape or tensor.dtype not in (torch.bfloat16, torch.float32)
                    or not torch.isfinite(tensor).all()):
                raise ValueError("invalid boundary cursor tensor")
            return tensor.to(device=weight.device, dtype=weight.dtype, copy=True)

        self.upper_hidden = restored(carried, (1, self.model.dim))
        for index, (pair, layer) in enumerate(zip(kv, self.model.layers, strict=True)):
            heads = layer.attn.num_heads
            slots = self.lower_capacity if index < self.model.boundary_upper_start else len(positions)
            keys, values = pair
            shape = (1, heads, slots, self.model.dim // heads)
            self.kv[index] = restored(keys, shape), restored(values, shape)
        self.position = position
        self.last_boundary = last_boundary
        self.boundary_positions.extend(positions)


@torch.inference_mode()
def evaluation_forward(model, tokens):
    logits, hidden = [], []
    for row in tokens.tolist():
        cache = model.new_kv_cache()
        scores, features = zip(*(cache._observe(byte) for byte in row), strict=True)
        logits.append(torch.stack(scores))
        hidden.append(torch.stack(features))
    output = torch.stack(hidden)
    return torch.stack(logits), output, output.new_zeros(()), [0.0] * len(model.layers)
