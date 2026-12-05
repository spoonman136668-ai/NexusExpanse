"""Causal byte-local and compact boundary attention."""

from collections import deque

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

STRUCTURAL = frozenset(b" \n\t\r.,;:()[]{}=+-*/<>")
BOUNDARY_MODES = ("structural",)


def shell_boundary_start(upper_start, enabled, kernel):
    if type(enabled) is not bool or type(kernel) is not int or not 1 <= kernel <= 64:
        raise ValueError("local byte shell requires a boolean flag and kernel in 1..64")
    if enabled:
        if type(upper_start) is not int or upper_start not in (-1, 0):
            raise ValueError("local byte shell requires boundary_upper_start 0")
        return 0
    if kernel != 5:
        raise ValueError("local convolution kernel requires the local byte shell")
    return upper_start


def lower_geometry(dim, n_heads, upper_start, lower_dim, lower_heads, *, local_byte_shell=False):
    """Validate the optional lower width and resolve its head count."""
    if type(lower_dim) is not int or type(lower_heads) is not int or lower_heads < 0:
        raise ValueError("lower dimension and heads must be nonnegative integers")
    if local_byte_shell:
        if lower_heads or not 0 <= lower_dim < dim:
            raise ValueError("local shell width must be smaller than dim and cannot have lower attention heads")
        return 0
    if lower_dim == 0:
        if lower_heads:
            raise ValueError("lower heads require a lower dimension")
        return 0
    if type(upper_start) is not int or upper_start <= 0 or not 0 < lower_dim < dim:
        raise ValueError("lower dimension must be smaller than dim and requires boundary_upper_start > 0")
    heads = lower_heads or max(1, n_heads * lower_dim // dim)
    if lower_dim % heads:
        raise ValueError("lower dimension must be divisible by lower heads")
    return heads


def boundary_mask(tokens, stride_cap):
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    # Work directly on byte IDs. A mask on 256 entries is shared by all lanes.
    delimiters = torch.zeros(256, dtype=torch.bool, device=tokens.device)
    delimiters[list(sorted(STRUCTURAL))] = True
    structural = delimiters[tokens] | (positions == 0)
    recent = torch.where(structural, positions, 0).cummax(dim=1).values
    return (positions - recent).remainder(stride_cap) == 0


def training_forward(model, tokens, targets):
    if model.local_encoder is None:
        hidden, mask = model._backbone_inputs(tokens)
    else:
        # The byte path has no attention mask and allocates no dense T-by-T tensor.
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = model.local_encoder(model.drop(model.emb(tokens) + model.pos_emb(positions)))
        mask = None
    skips, aux = [], hidden.new_zeros(())
    start = model.boundary_upper_start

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
    packed = hidden[rows, positions]
    if model.boundary_up_proj is not None:
        # Under autocast the projection can return BF16 while the residual is FP32.
        packed = model.boundary_up_proj(packed).to(upper.dtype)
    upper[rows, ranks] = packed
    # Padding is a trailing suffix in every row. The causal mask excludes it
    # for each real boundary, while padded queries retain valid attention.
    upper_mask = None if model.use_sdpa else torch.ones(
        width, width, dtype=torch.bool, device=tokens.device,
    ).triu(1)
    for layer in model.layers[start:]:
        upper, _, skipped = advance(layer, upper, upper_mask)
        skips.append(skipped)
    if model.boundary_down_proj is not None:
        compact = hidden.new_zeros(hidden.shape[0], width, hidden.shape[-1])
        compact[rows, ranks] = model.boundary_down_proj(upper[rows, ranks]).to(compact.dtype)
        upper = compact
    carried = upper.gather(1, counts.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
    fused = hidden + model.boundary_gate.tanh() * carried
    if model.local_decoder is not None:
        fused = model.local_decoder(fused)
    output = model.out_norm(fused)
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
        self.reset()

    def reset(self):
        self.position = 0
        self.upper_hidden = None
        self.last_boundary = 0
        self.boundary_positions = deque()
        self.kv = []
        weight = self.model.emb.weight
        self.local_history = ()
        if self.model.local_encoder is not None:
            shape = (self.model.local_conv_kernel - 1, weight.shape[1])
            self.local_history = (weight.new_zeros(shape), weight.new_zeros(shape))
        for index, layer in enumerate(self.model.layers):
            slots = self.limit if index < self.model.boundary_upper_start else 0
            heads = layer.attn.num_heads
            shape = (1, heads, slots, layer.attn.head_dim)
            self.kv.append((weight.new_empty(shape), weight.new_empty(shape)))

    @property
    def tensor_bytes(self):
        cache_bytes = sum(t.numel() * t.element_size() for pair in self.kv for t in pair)
        return (cache_bytes + sum(t.nbytes for t in self.local_history)
                + (0 if self.upper_hidden is None else self.upper_hidden.nbytes))

    @property
    def upper_slots(self):
        return tuple(pair[0].shape[2] for pair in self.kv[self.model.boundary_upper_start:])

    def _layer(self, index, layer, hidden, slot):
        attention = layer.attn
        packed = F.linear(layer.attn_norm(hidden), attention.in_proj_weight, attention.in_proj_bias)
        q, k, v = packed.unflatten(-1, (3, attention.num_heads, -1)).unsqueeze(3).unbind(1)
        keys, values = self.kv[index]
        if index < self.model.boundary_upper_start:
            keys[:, :, slot:slot + 1].copy_(k)
            values[:, :, slot:slot + 1].copy_(v)
            resident = min(self.position + 1, self.limit)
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
        if self.boundary_positions and pos - self.boundary_positions[0] >= self.limit:
            self.boundary_positions.popleft()
            for index in range(model.boundary_upper_start, len(model.layers)):
                keys, values = self.kv[index]
                self.kv[index] = (keys[:, :, 1:].clone(), values[:, :, 1:].clone())
        lower = (model.emb.weight[byte] + model.pos_emb.weight[slot])[None]
        if model.local_encoder is not None:
            lower = model.local_encoder.step(lower, self.local_history[0], pos)
        for index in range(model.boundary_upper_start):
            lower = self._layer(index, model.layers[index], lower, slot)
        if pos == 0 or byte in STRUCTURAL or pos - self.last_boundary == model.boundary_stride_cap:
            upper = lower if model.boundary_up_proj is None else model.boundary_up_proj(lower)
            for index in range(model.boundary_upper_start, len(model.layers)):
                upper = self._layer(index, model.layers[index], upper, slot)
            self.upper_hidden = upper if model.boundary_down_proj is None else model.boundary_down_proj(upper)
            self.last_boundary = pos
            self.boundary_positions.append(pos)
        fused = lower + model.boundary_gate.tanh() * self.upper_hidden
        if model.local_decoder is not None:
            fused = model.local_decoder.step(fused, self.local_history[1], pos)
        hidden = model.out_norm(fused)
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
        cursor = (self.position, self.last_boundary, tuple(self.boundary_positions), self.upper_hidden.cpu(),
                  tuple(tuple(t.cpu() for t in pair) for pair in self.kv))
        return (*cursor, tuple(t.cpu() for t in self.local_history)) if self.local_history else cursor

    @torch.inference_mode()
    def restore_cursor(self, cursor, event_count):
        if not isinstance(cursor, tuple) or len(cursor) != 5 + bool(self.local_history):
            raise ValueError("invalid boundary cursor layout")
        position, last_boundary, positions, carried, kv = cursor[:5]
        if (type(position) is not int or position <= self.limit or event_count != self.limit
                or type(last_boundary) is not int or not 0 <= last_boundary < position
                or position - last_boundary > self.model.boundary_stride_cap
                or any(type(slot) is not int or not position - self.limit <= slot < position for slot in positions)
                or tuple(sorted(set(positions))) != positions
                or (positions and positions[-1] != last_boundary)
                or (not positions and last_boundary >= position - self.limit)):
            raise ValueError("invalid boundary cursor positions")
        weight = self.model.emb.weight

        def restored(tensor, shape):
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype not in (torch.bfloat16, torch.float32)
                    or not torch.isfinite(tensor).all()):
                raise ValueError("invalid boundary cursor tensor")
            return tensor.to(device=weight.device, dtype=weight.dtype, copy=True)

        self.upper_hidden = restored(carried, (1, weight.shape[1]))
        for index, (pair, layer) in enumerate(zip(kv, self.model.layers, strict=True)):
            heads = layer.attn.num_heads
            slots = self.limit if index < self.model.boundary_upper_start else len(positions)
            keys, values = pair
            shape = (1, heads, slots, layer.attn.head_dim)
            self.kv[index] = restored(keys, shape), restored(values, shape)
        if self.local_history:
            local = cursor[5]
            if not isinstance(local, tuple) or len(local) != len(self.local_history):
                raise ValueError("invalid local byte shell cursor")
            self.local_history = tuple(
                restored(tensor, state.shape) for tensor, state in zip(local, self.local_history, strict=True)
            )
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


def calibrate_gates(model, batches):
    """Collect scores on the actual byte and boundary queries for each layer."""
    for layer in model.layers:
        ffn = layer.ffn
        if not ffn.enable_skip:
            continue
        scores = []
        hook = layer.ffn_norm.register_forward_hook(
            lambda _module, _inputs, output: scores.append(ffn.gate_scores(output).flatten())
        )
        try:
            for tokens, _ in batches:
                evaluation_forward(model, tokens)
        finally:
            hook.remove()
        ffn.tau_eval.copy_(torch.quantile(torch.cat(scores), ffn.target_skip_rate))
