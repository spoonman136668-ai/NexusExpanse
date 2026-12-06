"""Single-stream and batched inference caches for the attention backbone."""
from collections import deque
from copy import deepcopy

import torch
import torch.nn.functional as F

from nexus_expanse.dola import DoLa


def _check_stride(stride, limit):
    if type(stride) is not int or not 1 <= stride <= limit:
        raise ValueError("KV eviction stride must be in 1..context length")


def _bf16_model(model, device):
    if device.type not in ("cpu", "cuda"):
        raise ValueError("BF16 decode requires a CPU or CUDA device")
    if device.type == "cuda":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("BF16 decode requires native CUDA BF16 support")
    return deepcopy(model).to(device=device, dtype=torch.bfloat16)


def _project(packed, attn):
    if packed.device.type == "cpu" and packed.dtype == torch.float32:
        return torch.ops.aten._transform_bias_rescale_qkv(packed, attn.in_proj_bias, attn.num_heads)
    heads = attn.num_heads
    dim = attn.embed_dim // heads
    q, k, v = (packed + attn.in_proj_bias).unflatten(-1, (3, heads, dim)).permute(2, 0, 3, 1, 4)
    return q * dim ** -0.5, k, v


def _write_attention(q, k, v, keys, values, pos):
    keys[:, :, pos:pos + 1].copy_(k)
    values[:, :, pos:pos + 1].copy_(v)
    # Only observed positions are present. The projection already scaled Q.
    return F.scaled_dot_product_attention(q, keys[:, :, :pos + 1], values[:, :, :pos + 1], scale=1.0)


class CausalKVCache:
    """One owner per stream. Freeze weights/calibration before constructing it.

    Fully open gates (tau=-inf) give always-on evaluation in the same numerical
    geometry. Learned absolute positions require a rebuild when the window rolls.
    """
    def __init__(self, model, *, batched=False, fast_kv_cache=False, kv_evict_stride=1,
                 fast_bf16_decode=False, dola_layer=-1, dola_alpha=0.5, dola_plausibility=0.1, cache_dola=True):
        _check_stride(kv_evict_stride, model.max_seq_len)
        if fast_bf16_decode and model.emb.weight.dtype == torch.float32:
            model = _bf16_model(model, model.emb.weight.device)
        weight = model.emb.weight
        expected_dtype = torch.bfloat16 if fast_bf16_decode else torch.float32
        if model.training or weight.dtype != expected_dtype:
            raise ValueError("cache requires frozen eval weights in the configured decode dtype")
        self.device = weight.device
        self.batched = batched
        self.fast_kv_cache = fast_kv_cache
        self.kv_evict_stride = kv_evict_stride
        self.fast_bf16_decode = fast_bf16_decode
        self.probe = None
        if not torch.backends.mha.get_fastpath_enabled() or any(
            not l.ffn.enable_skip or l.attn.num_heads % 2 for l in model.layers
        ):
            raise ValueError('cache requires fixed evaluation geometry and native self-attention')
        if fast_kv_cache and any(not bool(torch.isneginf(l.ffn.tau_eval)) for l in model.layers):
            raise ValueError("fast KV cache requires fully open FFN gates")
        self.model = model
        self.dola = None if dola_layer == -1 else DoLa(dola_layer, dola_alpha, dola_plausibility)
        if self.dola is not None:
            self.dola.validate(model)
        self.limit = model.max_seq_len
        self.history = deque(maxlen=self.limit)
        self.mask = torch.ones(self.limit,self.limit,dtype=torch.bool,device=self.device).triu(1)
        self.kv = []
        for layer in model.layers:
            heads = layer.attn.num_heads
            shape = (heads,self.limit,model.dim//heads)
            self.kv.append((weight.new_zeros(shape), weight.new_zeros(shape)))
        self.reset()

    def reset(self):
        self.history.clear()
        self.active = [0] * len(self.kv)
        for keys,values in self.kv:
            keys.zero_()
            values.zero_()

    @property
    def tensor_bytes(self):
        return self.mask.numel() + sum(t.numel()*t.element_size() for pair in self.kv for t in pair)

    @torch.inference_mode()
    def append(self, byte):
        if not isinstance(byte,int) or not 0 <= byte <= 255:
            raise ValueError('expected raw byte')
        if len(self.history) == self.limit:
            retained = list(self.history)[self.kv_evict_stride:]
            if self.batched or self.kv_evict_stride > 1:
                return self.rebuild([*retained, byte])
            self.reset()
            for previous in retained:
                self._step(previous)
        return self._fast_step(byte) if self.fast_kv_cache else self._step(byte)

    @torch.inference_mode()
    def rebuild(self, events):
        """Rebase learned absolute positions and both KV and FFN cursors together."""
        length = len(events)
        if not 1 <= length <= self.limit:
            raise ValueError("expected a nonempty cache window")
        tokens = torch.tensor([list(events)], device=self.device)
        m = self.model
        x, mask = m._backbone_inputs(tokens)
        if self.probe is not None:
            self.probe.begin(x, length)
        self.reset()
        self.history.extend(events)
        tap = -1 if self.dola is None else self.dola.layer
        for i, layer in enumerate(m.layers):
            weight = layer.attn.in_proj_weight
            packed = F.linear(layer.attn_norm(x), weight)
            q, k, v = _project(packed, layer.attn)
            keys, values = self.kv[i]
            keys[:, :length].copy_(k[0, :, :length])
            values[:, :length].copy_(v[0, :, :length])
            if self.probe is not None and self.probe.decompose:
                earlier = x
                x = layer.attention_residual(x, mask)
                # Only the decision row is decomposed. The native residual
                # above remains the baseline for both capture and patching.
                query = q[0, :, length - 1:length]
                scores = torch.bmm(query, k[0, :, :length].transpose(1, 2))
                context = torch.bmm(scores.softmax(-1), v[0, :, :length]).reshape(-1)
                x = self.probe.attention(i, earlier, x, context, layer.attn.out_proj, layer.attn.num_heads)
            else:
                x = layer.attention_residual(x, mask)
            delta, _, deep = layer.ffn(layer.ffn_norm(x), valid_length=length)
            self.active[i] = int(deep.sum().item())
            mlp = layer.ffn_drop(delta)
            x = x + mlp
            if self.probe is not None:
                x = self.probe.addition(i, "mlp", x, mlp)
                x = self.probe.residual(i, x)
            if i == tap:
                shallow = x[0, length - 1]
        deep = F.linear(m.out_norm(x), m.readout_weight)[0, length - 1].clone()
        return deep if self.dola is None else self.dola.readout(m, deep, shallow)

    @torch.inference_mode()
    def fork_candidates(self, count, *, max_appends=None):
        """Fork a prefilled, fully open cache into independent, fixed-size lanes."""
        if self.dola is not None:
            raise ValueError("DoLa uses independent scalar candidate cursors")
        if type(count) is not int or count < 1 or not self.history:
            raise ValueError("expected a positive candidate count and prefilled cache")
        if max_appends is not None and (type(max_appends) is not int or max_appends < 1):
            raise ValueError("expected a positive append budget")
        if any(not bool(torch.isneginf(layer.ffn.tau_eval)) for layer in self.model.layers):
            raise ValueError("candidate batches require fully open FFN gates")
        room = self.limit - len(self.history)
        capacity = room if max_appends is None else min(room, max_appends)
        return CandidateKVCache(self, count, capacity, fast_kv_cache=self.fast_kv_cache,
                                kv_evict_stride=self.kv_evict_stride, fast_bf16_decode=self.fast_bf16_decode)

    def _fast_step(self, byte):
        pos = len(self.history)
        self.history.append(byte)
        m = self.model
        x = (m.emb.weight[byte] + m.pos_emb.weight[pos])[None]
        tap = -1 if self.dola is None else self.dola.layer
        for index, (layer, (keys, values)) in enumerate(zip(m.layers, self.kv, strict=True)):
            attn = layer.attn
            q, k, v = _project(F.linear(layer.attn_norm(x), attn.in_proj_weight)[:, None], attn)
            context = _write_attention(q, k, v, keys[None], values[None], pos).reshape(1, -1)
            x = x + attn.out_proj(context)
            h = layer.ffn_norm(x)
            x = x + layer.ffn.fc2(F.silu(layer.ffn.fc1(h)))
            if index == tap:
                shallow = x[0]
        deep = F.linear(m.out_norm(x), m.readout_weight)[0]
        return deep if self.dola is None else self.dola.readout(m, deep, shallow)

    def _step(self, byte):
        pos = len(self.history)
        self.history.append(byte)
        m = self.model
        x = m.emb.weight[byte] + m.pos_emb.weight[pos]
        # Preserve the reference BLAS geometry at discrete gates. Scratch rows
        # are zeros; historical projected keys and values come only from cache.
        scratch = x.new_zeros(self.limit,m.dim)
        tap = -1 if self.dola is None else self.dola.layer
        for i,layer in enumerate(m.layers):
            attn = layer.attn
            scratch.zero_()
            scratch[pos] = layer.attn_norm(x)
            packed = F.linear(scratch,attn.in_proj_weight)[None]
            q,k,v = _project(packed, attn)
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
            if i == tap:
                shallow = x
        scratch.zero_()
        scratch[pos] = m.out_norm(x)
        deep = F.linear(scratch,m.readout_weight)[pos].clone()
        return deep if self.dola is None else self.dola.readout(m, deep, shallow)


class CandidateKVCache:
    """Always-on attention for a fixed batch of independent candidate streams."""

    @torch.inference_mode()
    def __init__(self, source, count, capacity, *, fast_kv_cache=False, kv_evict_stride=1,
                 fast_bf16_decode=False):
        self.model, self.device, self.limit = source.model, source.device, source.limit
        _check_stride(kv_evict_stride, self.limit)
        self.fast_kv_cache = fast_kv_cache
        self.kv_evict_stride = kv_evict_stride
        self.fast_bf16_decode = fast_bf16_decode
        self.rebuild_count = 0
        cast = fast_bf16_decode and self.model.emb.weight.dtype != torch.bfloat16
        if cast:
            self.model = _bf16_model(self.model, self.device)
        prompt = torch.tensor(list(source.history), device=self.device)
        self.tokens = prompt.expand(count, -1).clone()
        self.prompt_length = len(source.history)
        self.count = count
        self.capacity = capacity
        self.kv = []
        if fast_kv_cache:
            weight = self.model.emb.weight
            self.token_buffer = prompt.new_empty((count, self.limit))
            self.token_buffer[:, :self.prompt_length].copy_(self.tokens)
            self.tokens = self.token_buffer[:, :self.prompt_length]
            for keys, values in source.kv:
                heads, _, width = keys.shape
                shape = (count, heads, self.limit, width)
                pair = (weight.new_empty(shape), weight.new_empty(shape))
                for target, origin in zip(pair, (keys, values), strict=True):
                    if not cast:
                        target[:, :, :self.prompt_length].copy_(origin[:, :self.prompt_length])
                self.kv.append(pair)
        elif capacity and not cast:
            # The immutable prompt KV is shared. Only continuation slots need per-lane storage.
            for keys, values in source.kv:
                heads, _, width = keys.shape
                shape = (count, heads, capacity, width)
                self.kv.append((keys[:, :self.prompt_length].clone(), values[:, :self.prompt_length].clone(),
                                keys.new_empty(shape), values.new_empty(shape)))
        if cast:
            self._rebuild_window(self.tokens, refill=bool(capacity) or fast_kv_cache)

    @staticmethod
    def _feed_forward(layer, x):
        return x + layer.ffn.fc2(F.silu(layer.ffn.fc1(layer.ffn_norm(x))))

    def _rebuild_window(self, tokens, *, refill):
        model = self.model
        length = tokens.shape[1]
        x = model.emb(tokens) + model.pos_emb.weight[:length]
        split = []
        for i, layer in enumerate(model.layers):
            attn = layer.attn
            q, k, v = _project(F.linear(layer.attn_norm(x), attn.in_proj_weight), attn)
            if refill and self.fast_kv_cache:
                keys, values = self.kv[i]
                keys[:, :, :length].copy_(k)
                values[:, :, :length].copy_(v)
            elif refill:
                shape = (self.count, attn.num_heads, self.capacity, k.shape[-1])
                split.append((k.contiguous(), v.contiguous(), k.new_empty(shape), v.new_empty(shape)))
            context = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0)
            context = context.transpose(1, 2).reshape(self.count, length, -1)
            x = self._feed_forward(layer, x + attn.out_proj(context))
        if refill and not self.fast_kv_cache:
            self.kv = split
        return F.linear(model.out_norm(x[:, -1]), model.readout_weight)

    def _append_fast(self, byte, pos):
        self.token_buffer[:, pos].copy_(byte)
        self.tokens = self.token_buffer[:, :pos + 1]
        model = self.model
        x = model.emb(byte) + model.pos_emb.weight[pos]
        for layer, (keys, values) in zip(model.layers, self.kv, strict=True):
            attn = layer.attn
            q, k, v = _project(F.linear(layer.attn_norm(x), attn.in_proj_weight)[:, None], attn)
            context = _write_attention(q, k, v, keys, values, pos).reshape(self.count, -1)
            x = self._feed_forward(layer, x + attn.out_proj(context))
        return F.linear(model.out_norm(x), model.readout_weight)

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
        if pos == self.limit:
            self.rebuild_count += 1
            if self.kv_evict_stride > 1:
                retained = torch.cat((self.tokens[:, self.kv_evict_stride:], byte[:, None]), dim=1)
                if self.fast_kv_cache:
                    self.token_buffer[:, :retained.shape[1]].copy_(retained)
                    retained = self.token_buffer[:, :retained.shape[1]]
                self.tokens = retained
                self.prompt_length = retained.shape[1]
                self.capacity = self.limit - self.prompt_length
                return self._rebuild_window(retained, refill=True)
            if self.fast_kv_cache:
                self.token_buffer.copy_(torch.cat((self.tokens[:, 1:], byte[:, None]), dim=1))
                return self._rebuild_window(self.tokens, refill=False)
            self.tokens = torch.cat((self.tokens[:, 1:], byte[:, None]), dim=1)
            # A full window must rebase absolute positions after each append.
            x = model.emb(self.tokens) + model.pos_emb.weight
            for layer in model.layers:
                x = x + layer.attn.out_proj(layer.sdpa_context(layer.attn_norm(x)))
                x = self._feed_forward(layer, x)
            return F.linear(model.out_norm(x[:, -1]), model.readout_weight)

        if self.fast_kv_cache:
            return self._append_fast(byte, pos)
        self.tokens = torch.cat((self.tokens, byte[:, None]), dim=1)
        x = model.emb(byte) + model.pos_emb.weight[pos]
        for layer, (prefix_k, prefix_v, keys, values) in zip(model.layers, self.kv, strict=True):
            attn = layer.attn
            packed = F.linear(layer.attn_norm(x), attn.in_proj_weight)[:, None]
            q, k, v = _project(packed, attn)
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
