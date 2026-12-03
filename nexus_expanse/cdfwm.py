"""Delimiter-gated fast weights on a bounded raw-byte attention stream."""

import torch
from torch import nn
from torch.nn import functional as F


def delimiter_bytes(encoded):
    try:
        decoded = bytes.fromhex(encoded)
    except (TypeError, ValueError) as exc:
        raise ValueError("CD-FWM delimiters must be hexadecimal bytes") from exc
    if not decoded or len(set(decoded)) != len(decoded):
        raise ValueError("CD-FWM delimiters must be nonempty and unique")
    return bytes(sorted(decoded))


class DelimiterMemory(nn.Module):
    slots = 4

    def __init__(self, width, delimiters_hex, dim, layers):
        super().__init__()
        self.delimiters = delimiter_bytes(delimiters_hex)
        self.dim = dim
        self.layers = layers
        self.writer = nn.Linear(width, 2 * self.slots * dim, bias=False)
        self.query = nn.ModuleList(nn.Linear(width, self.slots * dim, bias=False) for _ in range(layers))
        self.output = nn.ModuleList(nn.Linear(self.slots * dim, width, bias=False) for _ in range(layers))
        self.gate = nn.Parameter(torch.zeros(layers))
        self.write_gates = nn.Linear(width, 2 * self.slots)
        nn.init.zeros_(self.write_gates.weight)
        nn.init.zeros_(self.write_gates.bias)

    def read(self, index, hidden, weight):
        query = self.query[index](hidden).unflatten(-1, (self.slots, self.dim))
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            normalized = F.normalize(query.float(), dim=-1)
            value = (weight @ normalized.unsqueeze(-1)).squeeze(-1)
        return self.gate[index].tanh() * self.output[index](value.flatten(1).to(hidden.dtype))

    def write(self, weight, hidden):
        keys, values = self.writer(hidden).unflatten(-1, (2, self.slots, self.dim)).unbind(1)
        alpha, beta = self.write_gates(hidden).float().unflatten(-1, (2, self.slots)).unbind(1)
        return self.update(
            weight, F.normalize(keys.float(), dim=-1), F.normalize(values.float(), dim=-1),
            0.8 + 0.2 * alpha.sigmoid(), beta.sigmoid(),
        )

    @staticmethod
    def update(weight, keys, values, alpha, beta):
        # State orientation is [value, key], so a read is W @ q.
        with torch.autocast(device_type=weight.device.type, enabled=False):
            error = values.unsqueeze(-1) - weight @ keys.unsqueeze(-1)
            merged = alpha[..., None, None] * weight + beta[..., None, None] * (error * keys.unsqueeze(-2))
            return merged / torch.linalg.matrix_norm(merged, keepdim=True).clamp_min(1.0)


class DelimiterStream:
    """Own one local KV ring and one shared fast-weight matrix per slot.

    The same per-byte kernels drive full forwards and incremental inference.
    Learned positions wrap with the ring. Existing KV entries retain their
    original position and memory context, including after eviction.
    """

    batched = False
    kv_evict_stride = 1
    probe = None

    def __init__(self, backbone, *, batch=1, differentiable=False):
        self.backbone = backbone
        self.batch = batch
        self.differentiable = differentiable
        self.reset()

    def reset(self):
        model = self.backbone
        self.position = 0
        self.kv = []
        for layer in model.layers:
            heads = layer.attn.num_heads
            shape = (self.batch, heads, model.max_seq_len, model.dim // heads)
            self.kv.append([] if self.differentiable else (
                model.emb.weight.new_zeros(shape), model.emb.weight.new_zeros(shape)))
        memory = model.cdfwm
        self.weight = None if memory is None else model.emb.weight.new_zeros(
            (self.batch, memory.slots, memory.dim, memory.dim), dtype=torch.float32,
        )

    @property
    def memory_bytes(self):
        if self.weight is None:
            return 0
        return self.weight.numel() * self.weight.element_size()

    @property
    def tensor_bytes(self):
        return self.memory_bytes + sum(t.numel() * t.element_size() for entry in self.kv for t in entry)

    def _context(self, index, layer, hidden, slot):
        attn = layer.attn
        packed = F.linear(layer.attn_norm(hidden), attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = packed.unflatten(-1, (3, attn.num_heads, -1)).unsqueeze(3).unbind(1)
        resident = min(self.position + 1, self.backbone.max_seq_len)
        entry = self.kv[index]
        if self.differentiable:
            if slot == len(entry):
                entry.append((k, v))
            else:
                entry[slot] = (k, v)
            keys, values = (torch.cat(parts, dim=2) for parts in zip(*entry, strict=True))
        else:
            keys, values = entry
            keys[:, :, slot:slot + 1].copy_(k)
            values[:, :, slot:slot + 1].copy_(v)
            keys, values = keys[:, :, :resident], values[:, :, :resident]
        context = F.scaled_dot_product_attention(
            q, keys.to(q.dtype), values.to(q.dtype), dropout_p=attn.dropout if layer.training else 0.0,
        )
        return attn.out_proj(context.reshape(self.batch, -1))

    def step(self, byte, writers=()):
        model = self.backbone
        memory = model.cdfwm
        slot = self.position % model.max_seq_len
        hidden = model.drop(model.emb(byte) + model.pos_emb.weight[slot])
        memory_start = len(model.layers) if memory is None else len(model.layers) - memory.layers
        for index, layer in enumerate(model.layers):
            hidden = hidden + layer.drop(self._context(index, layer, hidden, slot))
            if index >= memory_start:
                hidden = hidden + memory.read(index - memory_start, hidden, self.weight)
            ff = layer.ffn
            hidden = hidden + layer.ffn_drop(ff.fc2(F.silu(ff.fc1(layer.ffn_norm(hidden)))).to(hidden.dtype))
        if writers:
            if len(writers) == self.batch:
                self.weight = memory.write(self.weight, hidden)
            else:
                indices = torch.tensor(writers, device=hidden.device)
                written = memory.write(self.weight.index_select(0, indices), hidden.index_select(0, indices))
                self.weight = self.weight.index_copy(0, indices, written)
        self.position += 1
        normed = model.out_norm(hidden)
        return F.linear(normed, model.readout_weight), normed

    @torch.inference_mode()
    def append(self, byte):
        if self.probe is not None:
            raise ValueError("layer intervention probes are unavailable with CD-FWM")
        if type(byte) is not int or not 0 <= byte <= 255:
            raise ValueError("expected a raw byte")
        writers = (0,) if byte in self.backbone.cdfwm.delimiters else ()
        return self.step(torch.tensor([byte], device=self.backbone.emb.weight.device), writers)[0][0]

    def cursor(self):
        if not self.position:
            return None
        return (self.position, [(k.cpu(), v.cpu()) for k, v in self.kv],
                self.weight.cpu())

    @torch.inference_mode()
    def restore_cursor(self, cursor, event_count):
        if cursor is None:
            if event_count:
                raise ValueError("missing CD-FWM stream cursor")
            return
        position, kv, weight = cursor
        if type(position) is not int or position <= 0 or event_count != min(position, self.backbone.max_seq_len):
            raise ValueError("invalid CD-FWM stream position")
        entries = [(tensor, saved) for pair, saved_pair in zip(self.kv, kv, strict=True)
                   for tensor, saved in zip(pair, saved_pair, strict=True)]
        entries.append((self.weight, weight))
        for tensor, saved in entries:
            if (tensor.shape != saved.shape or not torch.isfinite(saved).all()
                    or saved.dtype not in (torch.float32, torch.bfloat16)):
                raise ValueError("invalid CD-FWM stream tensor")
            tensor.copy_(saved)
        self.position = position


def stream_forward(model, tokens):
    if tokens.ndim != 2 or not tokens.shape[1]:
        raise ValueError("CD-FWM requires a nonempty batch of raw-byte sequences")
    stream = DelimiterStream(model, batch=tokens.shape[0], differentiable=torch.is_grad_enabled())
    memory = model.cdfwm
    if memory is None:
        outputs = (stream.step(byte) for byte in tokens.unbind(1))
    else:
        # Inspect the raw byte IDs once. Only rows with a delimiter run the writer.
        rows = tokens.transpose(0, 1).tolist()
        outputs = (
            stream.step(byte, tuple(index for index, value in enumerate(row) if value in memory.delimiters))
            for byte, row in zip(tokens.unbind(1), rows, strict=True)
        )
    logits, hidden = zip(*outputs, strict=True)
    return torch.stack(logits, dim=1), torch.stack(hidden, dim=1)
