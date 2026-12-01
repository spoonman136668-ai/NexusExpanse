"""Fixed-stride causal global context and local byte decoding."""

import torch
from torch import nn
import torch.nn.functional as F


PATCH_SIZES = (1, 2, 4, 8, 16)


class BytePatchLayers(nn.Module):
    def __init__(self, dim, size, dropout):
        super().__init__()
        width = max(8, 2 * (dim // 8))
        self.size = size
        self.project = nn.Linear(size * dim, dim)
        self.global_norm = nn.LayerNorm(dim)
        self.bos = nn.Parameter(torch.zeros(dim))
        self.pad = nn.Parameter(torch.zeros(dim))
        self.local_positions = nn.Parameter(torch.zeros(size, width))
        self.input = nn.Linear(dim, width, bias=False)
        self.output = nn.Linear(width, dim, bias=False)
        self.local = nn.TransformerEncoderLayer(width, 2, dim_feedforward=2 * width, dropout=dropout,
                                                activation="gelu", batch_first=True, norm_first=True)
        self.register_buffer("mask", torch.ones(size, size, dtype=torch.bool).triu(1), persistent=False)

    def embed(self, embedding, patches):
        return self.project(embedding(patches).flatten(-2))

    def decode(self, context, inputs):
        local = self.input(inputs + context.unsqueeze(1)) + self.local_positions
        return self.output(self.local(local, src_mask=self.mask))


class BytePatchStream:
    """An aligned global KV cursor plus the current incomplete byte patch."""

    batched = False
    observe_every_byte = True

    def __init__(self, backbone):
        from nexus_expanse.kv_cache import CausalKVCache

        self.backbone = backbone
        self.device = backbone.emb.weight.device
        self.global_cache = CausalKVCache(backbone, batched=True, patches=True)
        self.reset()

    def reset(self):
        self.global_cache.reset()
        self.partial = bytearray()
        self.context = None

    @property
    def tensor_bytes(self):
        return self.global_cache.tensor_bytes

    @property
    def global_entries(self):
        return len(self.global_cache.history)

    def snapshot(self):
        return [None if event is None else event.hex() for event in self.global_cache.history], self.partial.hex()

    @torch.inference_mode()
    def restore(self, saved):
        events, partial = saved
        size = self.backbone.patch_size
        if (type(partial) is not str or len(partial) >= 2*size or type(events) is not list
                or len(events) > self.global_cache.limit
                or any(not (item is None and i == 0 or type(item) is str and len(item) == 2*size)
                       for i, item in enumerate(events))):
            raise ValueError("invalid byte patch cursor")
        partial = bytes.fromhex(partial)
        events = [None if item is None else bytes.fromhex(item) for item in events]
        if (any(item is not None and len(item) != size for item in events)
                or not events and partial
                or events and len(events) < self.global_cache.limit and events[0] is not None):
            raise ValueError("invalid byte patch cursor")
        self.reset()
        if events and events[0] is None:
            for event in events:
                self.context = self.global_cache.append_patch(event)
        elif events:
            self.context = self.global_cache.rebuild(events)
        self.partial.extend(partial)
        return b"".join(item for item in events if item is not None) + partial

    @torch.inference_mode()
    def step(self, byte):
        if type(byte) is not int or not 0 <= byte <= 255:
            raise ValueError("expected raw byte")
        core = self.backbone
        layers = core.byte_patches
        if self.context is None:
            self.context = self.global_cache.append_patch(None)
        self.partial.append(byte)
        if len(self.partial) == layers.size:
            self.context = self.global_cache.append_patch(bytes(self.partial))
            self.partial.clear()
        pos = len(self.partial)
        ids = torch.tensor(list(self.partial), dtype=torch.long, device=self.device)
        embedded = core.emb(ids)
        inputs = torch.cat((layers.pad[None], embedded, embedded.new_zeros(layers.size - pos - 1, core.dim)))
        hidden = core.out_norm(layers.decode(self.context[None], inputs[None])[0, pos])
        return F.linear(hidden, core.readout_weight), hidden

    def append(self, byte):
        return self.step(byte)[0]


def forward_patched(core, tokens):
    """Training uses a vectorized lagged patch sequence and a causal local mask."""
    if tokens.ndim != 2 or not 1 <= tokens.shape[1] <= core.max_seq_len:
        raise ValueError("invalid raw byte sequence for patch training")
    batch, length = tokens.shape
    size, limit = core.patch_size, core.max_seq_len // core.patch_size
    patches = core.byte_patches
    complete = tokens[:, :length // size * size].reshape(batch, -1, size)
    encoded = patches.embed(core.emb, complete)
    bos = patches.bos.expand(batch, 1, -1)
    embeddings = torch.cat((bos, encoded), dim=1)

    def global_forward(x):
        count = x.shape[1]
        positions = torch.arange(count, device=x.device)
        x = core.drop(x + core.pos_emb(positions))
        mask = None if core.use_sdpa else torch.ones(count, count, dtype=torch.bool, device=x.device).triu(1)
        for layer in core.layers:
            x, _, _ = layer(x, mask, core.out_norm, core.readout_weight, valid_length=count)
        return patches.global_norm(x)

    contexts = global_forward(embeddings[:, :limit])
    if embeddings.shape[1] > limit:
        contexts = torch.cat((contexts, global_forward(embeddings[:, 1:])[:, -1:]), dim=1)
    count = contexts.shape[1]
    prefix = core.emb(F.pad(tokens, (0, count * size - length))).view(batch, count, size, core.dim)
    local_input = torch.cat((patches.pad.expand(batch, count, 1, -1), prefix[:, :, :size-1]), dim=2)
    hidden = patches.decode(contexts.flatten(0, 1), local_input.flatten(0, 1)).view(batch, count*size, core.dim)
    hidden = core.out_norm(hidden[:, 1:length+1])
    return F.linear(hidden, core.readout_weight), hidden
