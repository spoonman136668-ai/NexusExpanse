"""Chunk-causal fast weights on a bounded raw-byte attention stream."""

import torch
from torch import nn
from torch.nn import functional as F


class UniversalMemory(nn.Module):
    slots = 4

    def __init__(self, width, chunk_size, dim, layers):
        super().__init__()
        self.chunk_size = chunk_size
        self.dim = dim
        self.layers = layers
        self.writer = nn.Linear(width, 2 * self.slots * dim, bias=False)
        self.query = nn.ModuleList(nn.Linear(width, self.slots * dim, bias=False) for _ in range(layers))
        self.output = nn.ModuleList(nn.Linear(self.slots * dim, width, bias=False) for _ in range(layers))
        self.gate = nn.Parameter(torch.zeros(layers))
        self.decay = nn.Parameter(torch.full((self.slots, 1, 1), 4.0))
        self.rate = nn.Parameter(torch.zeros(self.slots, 1, 1))

    def read(self, index, hidden, weight):
        query = self.query[index](hidden).unflatten(-1, (self.slots, self.dim))
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            normalized = F.normalize(query.float(), dim=-1)
            value = (weight @ normalized.unsqueeze(-1)).squeeze(-1)
        return self.gate[index].tanh() * self.output[index](value.flatten(1).to(hidden.dtype))

    def write_vectors(self, hidden):
        keys, values = self.writer(hidden).unflatten(-1, (2, self.slots, self.dim)).unbind(1)
        return F.normalize(keys.float(), dim=-1), F.normalize(values.float(), dim=-1)

    def update(self, weight, keys, values):
        # State orientation is [value, key], so a read is W @ q.
        with torch.autocast(device_type=weight.device.type, enabled=False):
            error = values - keys @ weight.transpose(-1, -2)
            delta = error.transpose(-1, -2) @ keys / self.chunk_size
            merged = self.decay.float().sigmoid() * weight + self.rate.float().sigmoid() * delta
            return merged / torch.linalg.matrix_norm(merged, keepdim=True).clamp_min(1.0)


class ChunkStream:
    """Own one local KV ring, one shared matrix, and one pending write chunk.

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
        memory = model.uttt
        if memory is None:
            self.weight, self.pending = None, ()
        else:
            shape = (self.batch, memory.slots, memory.dim, memory.dim)
            self.weight = model.emb.weight.new_zeros(shape, dtype=torch.float32)
            shape = (self.batch, memory.slots, memory.chunk_size, memory.dim)
            self.pending = [] if self.differentiable else (
                self.weight.new_zeros(shape), self.weight.new_zeros(shape))

    @property
    def memory_bytes(self):
        if self.weight is None:
            return 0
        return sum(t.numel() * t.element_size() for t in (self.weight, *self.pending))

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

    def step(self, byte):
        model = self.backbone
        memory = model.uttt
        slot = self.position % model.max_seq_len
        hidden = model.drop(model.emb(byte) + model.pos_emb.weight[slot])
        memory_start = len(model.layers) if memory is None else len(model.layers) - memory.layers
        for index, layer in enumerate(model.layers):
            hidden = hidden + layer.drop(self._context(index, layer, hidden, slot))
            if index >= memory_start:
                hidden = hidden + memory.read(index - memory_start, hidden, self.weight)
            ff = layer.ffn
            hidden = hidden + layer.ffn_drop(ff.fc2(F.silu(ff.fc1(layer.ffn_norm(hidden)))).to(hidden.dtype))
        if memory is not None:
            offset = self.position % memory.chunk_size
            key, value = memory.write_vectors(hidden)
            if self.differentiable:
                self.pending.append((key, value))
            else:
                self.pending[0][:, :, offset].copy_(key)
                self.pending[1][:, :, offset].copy_(value)
            if offset == memory.chunk_size - 1:
                if self.differentiable:
                    vectors = (torch.stack(part, dim=2) for part in zip(*self.pending, strict=True))
                    self.weight = memory.update(self.weight, *vectors)
                    self.pending.clear()
                else:
                    self.weight = memory.update(self.weight, *self.pending)
        self.position += 1
        normed = model.out_norm(hidden)
        return F.linear(normed, model.readout_weight), normed

    @torch.inference_mode()
    def append(self, byte):
        if self.probe is not None:
            raise ValueError("layer intervention probes are unavailable with uTTT")
        if type(byte) is not int or not 0 <= byte <= 255:
            raise ValueError("expected a raw byte")
        return self.step(torch.tensor([byte], device=self.backbone.emb.weight.device))[0][0]

    def cursor(self):
        if not self.position:
            return None
        return (self.position, [(k.cpu(), v.cpu()) for k, v in self.kv],
                self.weight.cpu(), tuple(t.cpu() for t in self.pending))

    @torch.inference_mode()
    def restore_cursor(self, cursor, event_count):
        if cursor is None:
            if event_count:
                raise ValueError("missing uTTT stream cursor")
            return
        position, kv, weight, pending = cursor
        if type(position) is not int or position <= 0 or event_count != min(position, self.backbone.max_seq_len):
            raise ValueError("invalid uTTT stream position")
        entries = [(tensor, saved) for pair, saved_pair in zip(self.kv, kv, strict=True)
                   for tensor, saved in zip(pair, saved_pair, strict=True)]
        entries.extend(zip(self.pending, pending, strict=True))
        entries.append((self.weight, weight))
        for tensor, saved in entries:
            if (tensor.shape != saved.shape or not torch.isfinite(saved).all()
                    or saved.dtype not in (torch.float32, torch.bfloat16)):
                raise ValueError("invalid uTTT stream tensor")
            tensor.copy_(saved)
        self.position = position


def stream_forward(model, tokens):
    if tokens.ndim != 2 or not tokens.shape[1]:
        raise ValueError("uTTT requires a nonempty batch of raw-byte sequences")
    stream = ChunkStream(model, batch=tokens.shape[0], differentiable=torch.is_grad_enabled())
    logits, hidden = zip(*(stream.step(byte) for byte in tokens.unbind(1)), strict=True)
    return torch.stack(logits, dim=1), torch.stack(hidden, dim=1)
