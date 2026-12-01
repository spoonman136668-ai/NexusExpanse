"""Causal delta-rule memory and fixed-window attention cursor for byte models."""

import torch
from torch import nn
import torch.nn.functional as F


class FastWeightMemory(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.rank = rank
        self.project = nn.Linear(width, 3 * rank + 2)
        self.output = nn.Linear(rank, width, bias=False)
        self.output_gate = nn.Parameter(torch.zeros(()))
        # Initialize a useful persistence horizon before the closed output gate learns.
        with torch.no_grad():
            self.project.bias[-2] = 6.0

    def inputs(self, hidden):
        k, value, q, alpha, beta = self.project(hidden).split(
            (self.rank, self.rank, self.rank, 1, 1), dim=-1)
        return (F.normalize(k, dim=-1), value.tanh(), F.normalize(q, dim=-1),
                alpha.clamp(-8, 8).sigmoid(), beta.clamp(-8, 8).sigmoid())

    def update(self, state, key, value, query, alpha, beta):
        read = (state @ query.unsqueeze(-1)).squeeze(-1)
        residual = value - (state @ key.unsqueeze(-1)).squeeze(-1)
        state = alpha.unsqueeze(-1) * state + (beta * residual).unsqueeze(-1) * key.unsqueeze(-2)
        return self.output_gate.tanh() * self.output(read), state

    def forward(self, hidden, *, reset_interval=0):
        state = hidden.new_zeros(hidden.size(0), self.rank, self.rank)
        projected = [part.unbind(1) for part in self.inputs(hidden)]
        reads = []
        for pos, parts in enumerate(zip(*projected, strict=True)):
            if pos and reset_interval and pos % reset_interval == 0:
                state = torch.zeros_like(state)
            read, state = self.update(state, *parts)
            reads.append(read)
        return hidden + torch.stack(reads, dim=1)


class FastWeightStream:
    """Caches only the fixed attention window and one matrix per enabled layer."""

    batched = False

    def __init__(self, model, batch=1):
        self.model = model
        self.device = model.emb.weight.device
        self.batch = batch
        self.probe = None
        self.reset()

    def reset(self):
        model = self.model
        weight = model.emb.weight
        shape = (self.batch, model.n_heads, model.max_seq_len, model.dim // model.n_heads)
        self.keys = [weight.new_zeros(shape) for _ in model.layers]
        self.values = [weight.new_zeros(shape) for _ in model.layers]
        rank = model.fast_weight_dim
        self.memory = [weight.new_zeros(self.batch, rank, rank) for _ in range(model.fast_weight_layers)]
        self.position = self.length = 0

    @property
    def memory_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.memory)

    @property
    def tensor_bytes(self):
        return self.memory_bytes + sum(t.numel() * t.element_size() for t in (*self.keys, *self.values))

    def export_state(self):
        return (self.position, self.length, self.keys, self.values, self.memory)

    def restore_state(self, state):
        position, length, keys, values, memory = state
        limit = self.model.max_seq_len
        if (type(position) is not int or not 0 <= position < limit or type(length) is not int
                or not 0 <= length <= limit or (length < limit and position != length)):
            raise ValueError("invalid fast-weight cache position")
        for actual, expected in ((keys, self.keys), (values, self.values), (memory, self.memory)):
            if not isinstance(actual, (tuple, list)) or len(actual) != len(expected):
                raise ValueError("invalid fast-weight cache layout")
            for src, target in zip(actual, expected, strict=True):
                if (not isinstance(src, torch.Tensor) or src.shape != target.shape or src.dtype != target.dtype
                        or not torch.isfinite(src).all()):
                    raise ValueError("invalid fast-weight cache tensor")
                target.copy_(src)
        self.position, self.length = position, length

    @torch.no_grad()
    def step(self, tokens):
        if self.probe is not None:
            raise ValueError("decomposition probes are unavailable for the fast-weight cursor")
        model = self.model
        pos = self.position
        self.length = min(self.length + 1, model.max_seq_len)
        x = model.emb(tokens) + model.pos_emb.weight[pos]
        offset = len(model.layers) - model.fast_weight_layers
        heads, head_dim = model.n_heads, model.dim // model.n_heads
        for index, layer in enumerate(model.layers):
            q, k, v = F.linear(layer.attn_norm(x), layer.attn.in_proj_weight,
                               layer.attn.in_proj_bias).view(self.batch, 3, heads, head_dim).unbind(1)
            keys, values = self.keys[index], self.values[index]
            keys[:, :, pos] = k
            values[:, :, pos] = v
            context = F.scaled_dot_product_attention(
                q.unsqueeze(2), keys[:, :, :self.length], values[:, :, :self.length])
            x = x + layer.attn.out_proj(context.reshape(self.batch, model.dim))
            if index >= offset:
                index_fw = index - offset
                module = model.fast_weight_memory[index_fw]
                read, self.memory[index_fw] = module.update(self.memory[index_fw], *module.inputs(x))
                x = x + read
            delta, _, _ = layer.ffn(layer.ffn_norm(x).unsqueeze(1), valid_length=1)
            x = x + delta[:, 0]
        self.position = (pos + 1) % model.max_seq_len
        hidden = model.out_norm(x)
        return F.linear(hidden, model.readout_weight), hidden

    def append(self, byte):
        if type(byte) is not int or not 0 <= byte <= 255:
            raise ValueError("expected raw byte")
        return self.step(torch.tensor([byte], device=self.device))[0][0]
