"""Training-only cached stem and reference-relative byte selection."""

from collections import OrderedDict, deque
from itertools import islice
import hashlib
import json
import re
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate_custody import finish_update, writer

SCHEMA = "nexus-rolling-stem-cache-v2"
SHARD_NAME = re.compile(r"shard-\d{6,}")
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


@contextmanager
def cache_lock(directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    token = hashlib.sha256(str(directory).encode()).hexdigest()[:24]
    with writer(directory.parent, f".stem-cache-{token}"):
        yield


def discard_exported_cache(directory, run_directory):
    with cache_lock(directory):
        manifest = directory / "manifest.json"
        if directory.is_symlink() or manifest.is_symlink() or not manifest.exists():
            return
        record = json.loads(manifest.read_bytes())
        if record.get("schema") == SCHEMA and record["identity"]["run_directory"] == str(run_directory):
            for path in directory.iterdir():
                if SHARD_NAME.fullmatch(path.name) and path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)


def _json_size(value):
    return len((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def _size(shape, kind):
    return math.prod(shape) * np.dtype(kind).itemsize


class StemCache:
    def __init__(self, directory, train, domains, block_count, *, context, width, reference,
                 quant="int8", max_bytes=16_000_000_000):
        self.directory, self.context, self.width, self.reference = directory, context, width, reference
        self.quant, self.max_bytes = quant, max_bytes
        self.offsets = {}
        self.segments = []
        self.count = 0
        for domain in domains:
            data = train[domain]
            count = block_count(data, context)
            self.offsets[data] = self.count
            self.segments.append((self.count, data, count))
            self.count += count
        self.resident = OrderedDict()
        self.occupied = self.peak_bytes = self.built = self.evicted = 0
        self.build_seconds = 0.0

    def _group(self, start, stop):
        return [(data, index - offset) for offset, data, count in self.segments
                for index in range(max(start, offset), min(stop, offset + count))]

    def _layout(self, rows):
        layout = [("hidden.bin", (rows, self.context, self.width), "i1" if self.quant == "int8" else "<u2")]
        if self.quant == "int8":
            layout.append(("scale.bin", (rows, self.context, 1), "<f2"))
        if self.reference:
            layout.append(("reference.bin", (rows, self.context), "<f2"))
        return layout

    def _layout_for(self, shard):
        return self._layout(min(self.shard_rows, self.count - shard * self.shard_rows))

    def _record(self, layout, hashes=None):
        return dict(shards=hashes if hashes is not None else {name: "0" * 64 for name, _, _ in layout})

    def _bundle_size(self, layout):
        return sum(_size(shape, kind) for _, shape, kind in layout) + _json_size(self._record(layout))

    def _path(self, shard):
        return self.directory / f"shard-{shard:06d}"

    @torch.no_grad()
    def _build(self, stage, shard, layout):
        model, depth, make_batch, device, dtype, batch_size = self.builder
        start = shard * self.shard_rows
        group = self._group(start, start + layout[0][1][0])
        model.train()   # Zero dropout. Retain the native training attention kernels.
        maps = {name: np.memmap(stage / name, mode="w+", shape=shape, dtype=kind)
                for name, shape, kind in layout}
        for offset in range(0, len(group), batch_size):
            rows = group[offset:offset + batch_size]
            span = slice(offset, offset + len(rows))
            batch, keep, _ = make_batch(rows + [rows[-1]] * (batch_size - len(rows)))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=dtype == "bf16"):
                hidden, mask = stem_forward(model, batch[:, :-1], depth)
                if self.reference:
                    logits = upper_logits(model, hidden, mask, depth)
                    loss = byte_losses(logits, batch[:, 1:]).masked_fill(~keep, 0).half()
                    if not loss.isfinite().all():
                        raise ValueError("nonfinite FP16 reference losses")
                    maps["reference.bin"][span] = loss[:len(rows)].cpu().numpy()
            hidden = hidden[:len(rows)].float()
            if self.quant == "int8":
                minimum = torch.finfo(torch.float16).smallest_normal
                scale = (hidden.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(minimum).half()
                if not scale.isfinite().all():
                    raise ValueError("nonfinite INT8 activation scale")
                maps["scale.bin"][span] = scale.cpu().numpy()
                maps["hidden.bin"][span] = (hidden / scale.float()).round().clamp(-127, 127).to(torch.int8).cpu().numpy()
            else:
                maps["hidden.bin"][span] = hidden.bfloat16().cpu().view(torch.uint16).numpy()
        for mapping in maps.values():
            mapping.flush()
        del mapping, maps
        atomic(stage / "manifest.json", self._record(layout, {name: digest(stage / name) for name, _, _ in layout}))

    def _ensure(self, shard):
        import time

        if shard in self.resident:
            self.resident.move_to_end(shard)
            return
        layout = self._layout_for(shard)
        required = self._bundle_size(layout)
        while self.occupied + required > self.max_bytes:
            old, size = self.resident.popitem(last=False)
            shutil.rmtree(self._path(old))
            self.occupied -= size
            self.evicted += 1
        if required > shutil.disk_usage(self.directory).free:
            raise ValueError(f"stem cache needs {required} free bytes to build the next shard")
        started = time.perf_counter()
        with TemporaryDirectory(prefix=".partial-", dir=self.directory) as tmp:
            stage = Path(tmp) / "bundle"
            stage.mkdir()
            self._build(stage, shard, layout)
            stage.replace(self._path(shard))
        self.build_seconds += time.perf_counter() - started
        self.resident[shard] = required
        self.built += 1
        self.occupied += required
        self.peak_bytes = max(self.peak_bytes, self.occupied)

    def prepare(self, model, depth, make_batch, device, dtype, batch_size, identity):
        self.resident.clear()
        self.occupied = self.peak_bytes = self.built = self.evicted = 0
        self.build_seconds = 0.0
        self.builder = (model, depth, make_batch, device, dtype, batch_size)
        directory = self.directory
        manifest_path = directory / "manifest.json"
        key = dict(identity, width=self.width, context=self.context, cache_stem_layers=depth,
                   stem_cache_quant=self.quant, rows=self.count, reference=self.reference,
                   batch_size=batch_size, max_cache_bytes=self.max_bytes)
        # Reserve the exact manifest footprint and enough room for one row plus its bundle metadata.
        record = dict(schema=SCHEMA, identity=key, shard_rows=0)
        minimum = self._bundle_size(self._layout(1))
        if self.max_bytes < _json_size(record) + minimum:
            raise ValueError("stem cache cap is too small for one activation row and its manifests")
        self.shard_rows = min(SHARD_ROWS, 1 + (self.max_bytes - _json_size(record) - minimum)
                              // sum(_size(shape, kind) for _, shape, kind in self._layout(1)))
        record["shard_rows"] = self.shard_rows
        if _json_size(record) + self._bundle_size(self._layout(self.shard_rows)) > self.max_bytes:
            self.shard_rows -= 1
            record["shard_rows"] = self.shard_rows
        count = math.ceil(self.count / self.shard_rows)
        directory.mkdir(parents=True, exist_ok=True)
        if directory.is_symlink() or manifest_path.is_symlink():
            raise ValueError("stem cache path must be a regular managed directory")
        existing = json.loads(manifest_path.read_bytes()) if manifest_path.exists() else None
        if existing is not None and existing.get("schema") != SCHEMA:
            raise ValueError("unknown stem cache schema; use a fresh cache directory")
        entries = [path for path in directory.iterdir() if path != manifest_path]
        for path in entries:
            if existing is not None and path.name.startswith(".partial-") and path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
                continue
            if (existing is None or path.is_symlink() or not path.is_dir()
                    or not (SHARD_NAME.fullmatch(path.name) or path.name.startswith(".partial-"))):
                raise ValueError(f"unmanaged stem cache entry: {path.name}")
            if path.name.startswith(".partial-") or existing != record:
                shutil.rmtree(path)
        if existing != record:
            manifest_path.unlink(missing_ok=True)
            atomic(manifest_path, record)
        self.occupied = manifest_path.stat().st_size
        for path in sorted(directory.iterdir()):
            if path == manifest_path:
                continue
            shard = int(path.name.removeprefix("shard-"))
            if shard >= count or path != self._path(shard):
                raise ValueError("unexpected stem cache shard")
            layout = self._layout_for(shard)
            manifest = path / "manifest.json"
            hashes = json.loads(manifest.read_bytes())["shards"]
            if (manifest.is_symlink() or set(hashes) != {name for name, _, _ in layout}
                    or {item.name for item in path.iterdir()} != {*hashes, "manifest.json"}
                    or manifest.stat().st_size != _json_size(self._record(layout))):
                raise ValueError("stem cache shard list changed")
            for name, shape, kind in layout:
                file = path / name
                if file.is_symlink() or file.stat().st_size != _size(shape, kind) or digest(file) != hashes[name]:
                    raise ValueError(f"stem cache SHA-256 or size mismatch: {name}")
            size = self._bundle_size(layout)
            self.occupied += size
            self.resident[shard] = size
        if self.occupied > self.max_bytes:
            raise ValueError("existing stem cache exceeds disk cap")
        self.peak_bytes = self.occupied
        if self.occupied - sum(self.resident.values()) + sum(
                self._bundle_size(self._layout_for(i)) for i in range(count)) <= self.max_bytes:
            for shard in range(count):
                self._ensure(shard)
        return self.built > 0

    def read(self, rows, device):
        hidden, scales, reference = [], [], []
        for data, block in rows:
            shard, index = divmod(self.offsets[data] + block, self.shard_rows)
            self._ensure(shard)
            targets = {"hidden.bin": hidden, "scale.bin": scales, "reference.bin": reference}
            for name, shape, kind in self._layout_for(shard):
                mapped = np.memmap(self._path(shard) / name, mode="r", shape=shape, dtype=kind)
                targets[name].append(mapped[index].copy())
                del mapped
        stem = torch.from_numpy(np.stack(hidden)).to(device)
        if self.quant == "int8":
            stem = stem.float() * torch.from_numpy(np.stack(scales)).to(device=device, dtype=torch.float32)
        else:
            stem = stem.view(torch.bfloat16)
        ref = torch.from_numpy(np.stack(reference)).to(device=device, dtype=torch.float32) if self.reference else None
        return stem, ref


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
