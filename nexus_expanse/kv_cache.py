"""Single-stream and batched inference caches for the attention backbone."""
from collections import deque

import torch
import torch.nn.functional as F

from nexus_expanse import rotary


class CausalKVCache:
    """One owner per stream. Freeze weights/calibration before constructing it.

    Fully open gates (tau=-inf) give always-on evaluation in the same numerical
    geometry. Learned absolute positions require a rebuild when the window rolls.
    """
    def __init__(self, model, *, batched=False):
        weight = model.emb.weight
        if model.training or weight.dtype != torch.float32:
            raise ValueError('cache requires a frozen FP32 eval model')
        self.device = weight.device
        self.batched = batched
        if model.rotary is None and (not torch.backends.mha.get_fastpath_enabled() or any(
            not l.ffn.enable_skip or l.attn.num_heads % 2 for l in model.layers
        )):
            raise ValueError('cache requires fixed evaluation geometry and native self-attention')
        self.model = model
        self.limit = model.decode_context
        self.history = deque(maxlen=self.limit)
        self.rotary = RotaryKVState(model, 1) if model.rotary is not None else None
        if self.rotary is not None:
            return
        self.mask = torch.ones(self.limit,self.limit,dtype=torch.bool,device=self.device).triu(1)
        self.kv = []
        for layer in model.layers:
            heads = layer.attn.num_heads
            shape = (heads,self.limit,model.dim//heads)
            self.kv.append((weight.new_zeros(shape), weight.new_zeros(shape)))
        self.reset()

    def reset(self):
        self.history.clear()
        if self.rotary is not None:
            self.rotary.length = 0
            return
        self.active = [0] * len(self.kv)
        for keys,values in self.kv:
            keys.zero_()
            values.zero_()

    @property
    def tensor_bytes(self):
        if self.rotary is not None:
            return self.rotary.tensor_bytes
        return self.mask.numel() + sum(t.numel()*t.element_size() for pair in self.kv for t in pair)

    @torch.inference_mode()
    def append(self, byte):
        if not isinstance(byte,int) or not 0 <= byte <= 255:
            raise ValueError('expected raw byte')
        if len(self.history) == self.limit:
            retained = list(self.history)[1:]
            if self.batched or self.rotary is not None:
                return self.rebuild([*retained, byte])
            self.reset()
            for previous in retained:
                self._step(previous)
        if self.rotary is not None:
            logits = self.rotary.append(torch.tensor([byte], device=self.device))[0]
            self.history.append(byte)
            return logits
        return self._step(byte)

    def _project(self, packed, attn):
        if self.device.type == "cpu":
            return torch.ops.aten._transform_bias_rescale_qkv(packed, attn.in_proj_bias, attn.num_heads)
        heads = attn.num_heads
        dim = attn.embed_dim // heads
        q, k, v = (packed + attn.in_proj_bias).unflatten(-1, (3, heads, dim)).permute(2, 0, 3, 1, 4)
        return q * dim ** -0.5, k, v

    @torch.inference_mode()
    def rebuild(self, events):
        """Rebase learned absolute positions and both KV and FFN cursors together."""
        length = len(events)
        if not 1 <= length <= self.limit:
            raise ValueError("expected a nonempty cache window")
        tokens = torch.tensor([list(events)], device=self.device)
        if self.rotary is not None:
            logits = self.rotary.rebuild(tokens)[0]
            self.history.clear()
            self.history.extend(events)
            return logits
        m = self.model
        x, mask = m._backbone_inputs(tokens)
        self.reset()
        self.history.extend(events)
        for i, layer in enumerate(m.layers):
            weight = layer.attn.in_proj_weight
            packed = F.linear(layer.attn_norm(x), weight)
            _, k, v = self._project(packed, layer.attn)
            keys, values = self.kv[i]
            keys[:, :length].copy_(k[0, :, :length])
            values[:, :length].copy_(v[0, :, :length])
            x = layer.attention_residual(x, mask)
            delta, _, deep = layer.ffn(layer.ffn_norm(x), valid_length=length)
            self.active[i] = int(deep.sum().item())
            x = x + layer.ffn_drop(delta)
        return F.linear(m.out_norm(x), m.readout_weight)[0, length - 1].clone()

    @torch.inference_mode()
    def fork_candidates(self, count, *, max_appends=None):
        """Fork a prefilled, fully open cache into independent, fixed-size lanes."""
        if type(count) is not int or count < 1 or not self.history:
            raise ValueError("expected a positive candidate count and prefilled cache")
        if max_appends is not None and (type(max_appends) is not int or max_appends < 1):
            raise ValueError("expected a positive append budget")
        if any(not bool(torch.isneginf(layer.ffn.tau_eval)) for layer in self.model.layers):
            raise ValueError("candidate batches require fully open FFN gates")
        room = self.limit - len(self.history)
        capacity = room if max_appends is None else min(room, max_appends)
        return CandidateKVCache(self, count, capacity)

    def _step(self, byte):
        pos = len(self.history)
        self.history.append(byte)
        m = self.model
        x = m.emb.weight[byte] + m.pos_emb.weight[pos]
        # Preserve the reference BLAS geometry at discrete gates. Scratch rows
        # are zeros; historical projected keys and values come only from cache.
        scratch = x.new_zeros(self.limit,m.dim)
        for i,layer in enumerate(m.layers):
            attn = layer.attn
            scratch.zero_()
            scratch[pos] = layer.attn_norm(x)
            packed = F.linear(scratch,attn.in_proj_weight)[None]
            q,k,v = self._project(packed, attn)
            keys,values = self.kv[i]
            keys[:,pos] = k[0,:,pos]
            values[:,pos] = v[0,:,pos]
            scores = torch.bmm(q[0],keys.transpose(1,2))[None]
            mask = self.mask.expand_as(scores)
            if self.device.type == "cpu":
                weights = torch.ops.aten._masked_softmax(scores,mask,-1,2)[0]
            else:
                weights = scores.masked_fill(mask, -torch.inf).softmax(-1)[0]
            context = torch.bmm(weights,values)[:,pos].reshape(-1)
            scratch.zero_()
            scratch[pos] = context
            x = x + attn.out_proj(scratch)[pos]
            scratch.zero_()
            scratch[pos] = layer.ffn_norm(x)
            if layer.ffn.gate_scores(scratch)[pos] >= layer.ffn.tau_eval:
                slot = self.active[i] % 32
                tile = x.new_zeros(32,m.dim)
                tile[slot] = scratch[pos]
                x = x + layer.ffn.fc2(F.silu(layer.ffn.fc1(tile)))[slot]
                self.active[i] += 1
        scratch.zero_()
        scratch[pos] = m.out_norm(x)
        return F.linear(scratch,m.readout_weight)[pos].clone()


class CandidateKVCache:
    """Always-on attention for a fixed batch of independent candidate streams."""

    def __init__(self, source, count, capacity):
        self.model, self.device, self.limit = source.model, source.device, source.limit
        prompt = torch.tensor(list(source.history), device=self.device)
        self.tokens = prompt.expand(count, -1).clone()
        self.prompt_length = len(source.history)
        self.count = count
        self.capacity = capacity
        self.rotary = source.rotary.fork(count, capacity) if source.rotary is not None else None
        if self.rotary is not None:
            return
        self.kv = []
        if capacity:
            # The immutable prompt KV is shared. Only continuation slots need per-lane storage.
            for keys, values in source.kv:
                heads, _, width = keys.shape
                shape = (count, heads, capacity, width)
                self.kv.append((keys[:, :self.prompt_length].clone(), values[:, :self.prompt_length].clone(),
                                keys.new_empty(shape), values.new_empty(shape)))
        self._project = source._project

    @staticmethod
    def _feed_forward(layer, x):
        return x + layer.ffn.fc2(F.silu(layer.ffn.fc1(layer.ffn_norm(x))))

    @torch.inference_mode()
    def append(self, observed):
        if len(observed) != self.count or any(type(byte) is not int or not 0 <= byte <= 255 for byte in observed):
            raise ValueError("expected one raw byte per candidate lane")
        pos = self.tokens.shape[1]
        slot = pos - self.prompt_length
        if pos < self.limit and slot >= self.capacity:
            raise ValueError("candidate cache append budget exhausted")
        byte = torch.tensor(observed, device=self.device)
        model = self.model
        if self.rotary is not None:
            if pos == self.limit:
                self.tokens = torch.cat((self.tokens[:, 1:], byte[:, None]), dim=1)
                return self.rotary.rebuild(self.tokens)
            logits = self.rotary.append(byte)
            self.tokens = torch.cat((self.tokens, byte[:, None]), dim=1)
            return logits
        if pos == self.limit:
            self.tokens = torch.cat((self.tokens[:, 1:], byte[:, None]), dim=1)
            # A full window must rebase absolute positions after each append.
            x = model.emb(self.tokens) + model.pos_emb.weight
            for layer in model.layers:
                x = x + layer.attn.out_proj(layer.sdpa_context(layer.attn_norm(x)))
                x = self._feed_forward(layer, x)
            return F.linear(model.out_norm(x[:, -1]), model.readout_weight)

        self.tokens = torch.cat((self.tokens, byte[:, None]), dim=1)
        x = model.emb(byte) + model.pos_emb.weight[pos]
        for layer, (prefix_k, prefix_v, keys, values) in zip(model.layers, self.kv, strict=True):
            attn = layer.attn
            packed = F.linear(layer.attn_norm(x), attn.in_proj_weight)[:, None]
            q, k, v = self._project(packed, attn)
            keys[:, :, slot:slot + 1].copy_(k)
            values[:, :, slot:slot + 1].copy_(v)
            scores = torch.cat((q @ prefix_k.transpose(-1, -2),
                                q @ keys[:, :, :slot + 1].transpose(-1, -2)), dim=-1)
            first, second = scores.softmax(-1).split((self.prompt_length, slot + 1), dim=-1)
            context = (first @ prefix_v + second @ values[:, :, :slot + 1]).reshape(self.count, -1)
            x = self._feed_forward(layer, x + attn.out_proj(context))
        if pos + 1 == self.limit:
            self.kv.clear()
        return F.linear(model.out_norm(x), model.readout_weight)


class RotaryKVState:
    """Projected RoPE keys and values for independent lanes, grown on demand."""

    def __init__(self, model, count):
        self.model = model
        self.count = count
        self.length = 0
        self.capacity = 0
        self.kv = []

    @property
    def tensor_bytes(self):
        return sum(t.numel() * t.element_size() for pair in self.kv for t in pair)

    def _reserve(self, length):
        if length <= self.capacity:
            return
        capacity = min(self.model.decode_context, max(length, 2 * self.capacity, 16))
        weight = self.model.emb.weight
        new = []
        for layer in self.model.layers:
            shape = (self.count, layer.attn.num_heads, capacity, layer.attn.head_dim)
            new.append((weight.new_empty(shape), weight.new_empty(shape)))
        for past, current in zip(self.kv, new):
            for source, dest in zip(past, current, strict=True):
                dest[:, :, :self.length].copy_(source[:, :, :self.length])
        self.kv, self.capacity = new, capacity

    def fork(self, count, continuation_capacity):
        other = RotaryKVState(self.model, count)
        other._reserve(self.length + continuation_capacity)
        for prefix, dest in zip(self.kv, other.kv, strict=True):
            for source, copy in zip(prefix, dest, strict=True):
                copy[:, :, :self.length].copy_(source[:, :, :self.length])
        other.length = self.length
        return other

    def rebuild(self, tokens):
        length = tokens.shape[1]
        results, projected = self.model._rope_eval(tokens, save_kv=True)
        self.length = 0
        self._reserve(length)
        for past, current in zip(projected, self.kv, strict=True):
            for source, dest in zip(past, current, strict=True):
                dest[:, :, :length].copy_(source)
        self.length = length
        return results[0][:, -1].clone()

    def append(self, observed):
        model = self.model
        x = model.emb(observed[:, None])
        exact = x.device.type == "cpu"
        end = self.length + 1
        self._reserve(end)
        phases = model.rotary.phases(self.length, end)
        for layer, (keys, values) in zip(model.layers, self.kv, strict=True):
            q, k, v = rotary.project_qkv(layer.attn, layer.attn_norm(x), phases, exact=exact)
            keys[:, :, self.length:end].copy_(k)
            values[:, :, self.length:end].copy_(v)
            context = rotary.context(q, keys[:, :, :end], values[:, :, :end], use_sdpa=model.use_sdpa)
            _, x, _, _ = rotary.eval_residual(layer, x, context, exact=exact)
        self.length = end
        readout = rotary.token_linear if exact else F.linear
        return readout(model.out_norm(x[:, 0]), model.readout_weight)
