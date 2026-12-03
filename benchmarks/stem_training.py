"""Training-only cached stem and reference-relative byte selection."""

from collections import deque
from itertools import islice
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate_custody import finish_update

SCHEMA = "nexus-bf16-stem-cache-v1"
SHARD_ROWS = 32
ROLLING_WINDOW = 256


def freeze_stem(model, depth):
    model.emb.requires_grad_(False)
    model.pos_emb.requires_grad_(False)
    for layer in islice(model.layers, depth):
        layer.requires_grad_(False)


def stem_forward(model, tokens, depth):
    x, mask = model._backbone_inputs(tokens)
    for layer in islice(model.layers, depth):
        x, _, _ = layer(x, mask, model.out_norm, model.readout_weight, valid_length=tokens.shape[1])
    return x, mask


def upper_logits(model, hidden, mask, depth, *, return_hidden=False):
    x = hidden.float()
    if mask is None and not model.use_sdpa:
        length = x.shape[1]
        mask = torch.ones((length, length), dtype=torch.bool, device=x.device).triu_(diagonal=1)
    for layer in islice(model.layers, depth, None):
        options = (x, mask, model.out_norm, model.readout_weight, None, x.shape[1])
        if model.training and model.grad_checkpoint and torch.is_grad_enabled():
            x, _, _ = checkpoint(layer, *options, use_reentrant=False)
        else:
            x, _, _ = layer(*options)
    logits = F.linear(model.out_norm(x), model.readout_weight)
    return (logits, x) if return_hidden else logits


def byte_losses(logits, targets):
    return F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")


def byte_rho_weights(delta, keep, top, anchor, seed):
    """Keep the largest excesses and inverse-probability-weight sampled remainder."""
    counts = keep.sum(dim=1, keepdim=True)
    top_counts = (counts.double() * top).ceil().long()
    positions = torch.arange(keep.shape[1], device=keep.device)
    order = delta.detach().masked_fill(~keep, -torch.inf).argsort(dim=1, descending=True, stable=True)
    chosen = torch.zeros_like(keep).scatter_(1, order, positions < top_counts) & keep
    remaining = keep & ~chosen
    available = counts - top_counts
    anchor_counts = torch.minimum((counts.double() * anchor).ceil().long(), available)
    generator = torch.Generator().manual_seed(seed % 2**64)
    uniform = torch.rand(keep.shape, generator=generator, device="cpu").to(keep.device)
    order = uniform.masked_fill(~remaining, torch.inf).argsort(dim=1, stable=True)
    sampled = torch.zeros_like(keep).scatter_(1, order, positions < anchor_counts) & remaining
    return chosen.float() + sampled.float() * (available / anchor_counts.clamp_min(1))


class SplitState:
    """Persist the rolling ablation history and actual optimizer cursor."""

    def __init__(self):
        self.optimizer_steps = 0
        self.excess = deque(maxlen=ROLLING_WINDOW)

    def skip(self, mean):
        if not math.isfinite(mean):
            raise ValueError("nonfinite mean excess surprisal")
        skip = len(self.excess) >= 5 and mean < sorted(self.excess)[math.ceil(len(self.excess) * .2) - 1]
        self.excess.append(mean)
        return skip

    def state_dict(self):
        return dict(optimizer_steps=self.optimizer_steps, excess=list(self.excess))

    def load_state_dict(self, state, planned_steps):
        steps, excess = state["optimizer_steps"], state["excess"]
        if (type(steps) is not int or not 0 <= steps <= planned_steps or type(excess) is not list
                or len(excess) > ROLLING_WINDOW or not all(math.isfinite(value) for value in excess)):
            raise ValueError("invalid cached stem training cursor")
        self.optimizer_steps = steps
        self.excess = deque(excess, maxlen=ROLLING_WINDOW)


class StemCache:
    def __init__(self, directory, train, domains, block_count, *, context, width, reference):
        self.directory, self.context, self.width, self.reference = directory, context, width, reference
        self.offsets = {}
        self.segments = []
        self.count = 0
        for domain in domains:
            data = train[domain]
            count = block_count(data, context)
            self.offsets[data] = self.count
            self.segments.append((data, count))
            self.count += count

    def _rows(self):
        return ((data, i) for data, count in self.segments for i in range(count))

    def _layout(self, shard):
        rows = min(SHARD_ROWS, self.count - shard * SHARD_ROWS)
        layout = [(f"hidden-{shard:06d}.bin", (rows, self.context, self.width), "<u2")]
        if self.reference:
            layout.append((f"reference-{shard:06d}.bin", (rows, self.context), "<f4"))
        return layout

    def _layout_all(self):
        return [item for i in range(math.ceil(self.count / SHARD_ROWS)) for item in self._layout(i)]

    @torch.no_grad()
    def _build(self, stage, model, depth, make_batch, device, dtype, batch_size, key):
        rows = self._rows()
        hashes = {}
        model.train()  # Native warm starts have zero dropout. Keep training attention kernels.
        for shard in range(math.ceil(self.count / SHARD_ROWS)):
            layout = self._layout(shard)
            maps = [np.memmap(stage / name, mode="w+", shape=shape, dtype=kind)
                    for name, shape, kind in layout]
            size = layout[0][1][0]
            for offset in range(0, size, batch_size):
                group = list(islice(rows, min(batch_size, size - offset)))
                padded = group + [group[-1]] * (batch_size - len(group))
                batch, keep, _ = make_batch(padded)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=dtype == "bf16"):
                    hidden, mask = stem_forward(model, batch[:, :-1], depth)
                    if self.reference:
                        logits = upper_logits(model, hidden, mask, depth)
                        losses = byte_losses(logits, batch[:, 1:]).masked_fill(~keep, 0)
                        maps[1][offset:offset + len(group)] = losses[:len(group)].float().cpu().numpy()
                maps[0][offset:offset + len(group)] = hidden[:len(group)].to(torch.bfloat16).cpu().view(torch.uint16).numpy()
            for mapping in maps:
                mapping.flush()
            del mapping, maps
            hashes.update((name, digest(stage / name)) for name, _, _ in layout)
        atomic(stage / "manifest.json", dict(schema=SCHEMA, identity=key, shards=hashes))

    def prepare(self, model, depth, make_batch, device, dtype, batch_size, identity):
        manifest_path = self.directory / "manifest.json"
        layout = self._layout_all()
        key = dict(**identity, width=self.width, context=self.context, depth=depth, rows=self.count,
                   reference=self.reference, batch_size=batch_size)
        if self.directory.exists():
            if not self.directory.is_dir() or self.directory.is_symlink() or not manifest_path.is_file():
                raise ValueError("stem cache location is not a managed cache")
            manifest = json.loads(manifest_path.read_bytes())
            if manifest.get("schema") != SCHEMA:
                raise ValueError("unknown stem cache schema")
            if manifest.get("identity") == key:
                hashes = manifest["shards"]
                if set(hashes) != {name for name, _, _ in layout}:
                    raise ValueError("stem cache shard list changed")
                for name, shape, kind in layout:
                    path = self.directory / name
                    if (path.is_symlink() or path.stat().st_size != math.prod(shape) * np.dtype(kind).itemsize
                            or digest(path) != hashes[name]):
                        raise ValueError(f"stem cache SHA-256 or size mismatch: {name}")
                return False
            # Only replace a directory we own under the run lock.
            shutil.rmtree(self.directory)
        need = sum(math.prod(shape) * np.dtype(kind).itemsize for _, shape, kind in layout)
        if need > shutil.disk_usage(self.directory.parent).free:
            raise ValueError(f"stem cache needs {need} available bytes")
        with TemporaryDirectory(prefix=".stem-cache-", dir=self.directory.parent) as tmp:
            stage = Path(tmp) / "bundle"
            stage.mkdir()
            self._build(stage, model, depth, make_batch, device, dtype, batch_size, key)
            stage.replace(self.directory)
        return True

    def read(self, rows, device):
        hidden, reference, maps = [], [], {}
        for data, block in rows:
            shard, index = divmod(self.offsets[data] + block, SHARD_ROWS)
            if shard not in maps:
                maps[shard] = [np.memmap(self.directory / name, mode="r", shape=shape, dtype=kind)
                               for name, shape, kind in self._layout(shard)]
            hidden.append(maps[shard][0][index])
            if self.reference:
                reference.append(maps[shard][1][index])
        stem = torch.from_numpy(np.stack(hidden)).view(torch.bfloat16).to(device)
        ref = torch.from_numpy(np.stack(reference)).to(device) if self.reference else None
        return stem, ref

    def discard_shards(self):
        """Keep the manifest as custody evidence after verified training completes."""
        for name, _, _ in self._layout_all():
            (self.directory / name).unlink(missing_ok=True)


def cached_update(model, optimizer, microbatches, cache, make_batch, state, args, device, first_micro):
    loss_total = 0.
    valid_total = seen = 0
    for index, rows in enumerate(microbatches):
        batch, keep, count = make_batch(rows)
        hidden, reference = cache.read(rows, device)
        seen += count
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.dtype == "bf16"):
            regularize = bool(args.vicreg.weight)
            output = upper_logits(model, hidden, None, args.cache_stem_layers, return_hidden=regularize)
            logits, pre_norm = output if regularize else (output, None)
            losses = byte_losses(logits, batch[:, 1:])
            if reference is None:
                loss = losses.masked_fill(~keep, 0).sum()
            else:
                delta = losses.detach() - reference
                if args.byte_rho_skip_threshold and state.skip(float(delta[keep].mean())):
                    continue
                micro = first_micro + index
                weights = byte_rho_weights(delta, keep, args.byte_rho_topk, args.byte_rho_anchor,
                                           args.seed + micro * 0x9E3779B97F4A7C15)
                loss = (losses.masked_fill(weights == 0, 0) * weights).sum()
        if regularize:
            loss = loss + args.vicreg.penalty(pre_norm, keep) * count
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite cached stem loss")
        loss.backward()
        loss_total += float(loss.detach())
        valid_total += count
    if valid_total:
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(valid_total)
        finish_update(model, optimizer)
        state.optimizer_steps += 1
    return (loss_total / valid_total if valid_total else 0.0), seen, bool(valid_total)
