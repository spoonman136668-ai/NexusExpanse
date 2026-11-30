"""One-shard-at-a-time checkpoint transport into a native raw-byte skill."""

from contextlib import contextmanager, nullcontext
from functools import partial
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import traceback

import torch
from torch.nn import functional as F

from benchmarks.gate_custody import peak_rss
from nexus_expanse.checkpoint_transport import CorrectedLinear, ImportedSkill
from nexus_expanse.deepseek_engram import engram_rows
from nexus_expanse.donor_assimilation import (
    forbid_donor_forward, graft_dense_to_monarch, graft_dense_to_monarch_blockwise,
)
from nexus_expanse.donor_cache_io import _decoder_types, token_bytes
from nexus_expanse.snapshot_quant import SNAPSHOT_QUANTS
from nexus_expanse.weight_editing import exact_skill_receipt, verify_skill

INITIAL_ALPHA = 0.25
ROW_CHUNK = 256
GRAM_MIN_VOCAB = 4096
STUDENT_DIMS = (32, 64, 128, 256, 512, 1024)
STUDENT_LAYERS = (2, 4, 6, 8, 12, 16)
ENGRAM_LAYERS = (1, 14)
LAYER_NUMBER = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.")
ATTENTION_WEIGHTS = ("v_proj", "o_proj")
MLA_WEIGHTS = ("wkv", "wo_a", "wo_b")
MLA_QUERY = ("wq_a", "wq_b")
MLP_WEIGHTS = ("up_proj", "down_proj")
OPTIONAL_WEIGHTS = ("q_proj", "k_proj", "input_layernorm", "post_attention_layernorm")
FP8_WEIGHTS = (torch.float8_e4m3fn, torch.float8_e5m2)
INTEGER_WEIGHTS = (torch.int8, torch.int16, torch.int32, torch.int64,
                   torch.uint8, torch.uint16, torch.uint32, torch.uint64)
HF_INDEX = "model.safetensors.index.json"
HF_TOKENIZER = "tokenizer.json"


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _local_file(root, name):
    path = root / name
    if Path(name).name != name or path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a local regular checkpoint file: {name}")
    return path


def _safetensor_reader(path):
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ValueError("the safetensors backend requires the local safetensors package") from exc
    return safe_open(str(path), framework="pt", device="cpu")


def _hf_source(repo):
    try:
        from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError as exc:
        raise ValueError("--hf-repo requires the huggingface_hub package") from exc

    try:
        revision = get_hf_file_metadata(hf_hub_url(repo, HF_INDEX)).commit_hash
    except HfHubHTTPError as exc:
        raise ValueError(f"could not resolve {HF_INDEX} for {repo}") from exc
    if not revision or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"Hugging Face did not report an immutable revision for {repo}")

    def download(name, directory):
        try:
            hf_hub_download(repo_id=repo, filename=name, revision=revision, local_dir=directory)
        except HfHubHTTPError as exc:
            raise ValueError(f"could not download {name} from {repo}") from exc
        return _local_file(directory, name)

    return download, revision


def _repeat_scale(scale, index, axis, block, extent):
    if isinstance(index, slice):
        start, stop, _ = index.indices(extent)
        first, end = start // block, (stop + block - 1) // block
        return scale.narrow(axis, first, end - first).float().repeat_interleave(block, dim=axis).narrow(
            axis, start % block, stop - start,
        )
    return scale.index_select(axis, index // block).float()


class _ScaledWeight:
    """Dequantize just the requested rows and columns of a mapped tensor."""

    def __init__(self, weight, scale, quantization):
        self.weight = weight
        self.shape = weight.shape
        self.ndim = weight.ndim
        if (self.ndim not in (1, 2) or not all(self.shape) or not isinstance(scale, torch.Tensor)
                or not (scale.is_floating_point() or scale.dtype in INTEGER_WEIGHTS)):
            raise ValueError("invalid quantized weight or scale")
        if scale.dtype == torch.uint8 and quantization.get("scale_fmt") == "ue8m0":
            scale = scale.view(torch.float8_e8m0fnu)
        self.block = None
        if scale.numel() == 1 and scale.ndim < 2:
            self.scale = scale.reshape(())
        elif scale.ndim == 1 and scale.shape[0] == self.shape[-1]:
            self.scale = scale
            self.axis = self.ndim - 1
        elif scale.ndim == 1 and self.ndim == 2 and scale.shape[0] == self.shape[0]:
            self.scale = scale
            self.axis = 0
        elif scale.ndim == self.ndim == 2 and all(0 < s <= n for n, s in zip(self.shape, scale.shape)):
            self.scale = scale
            configured = quantization.get("weight_block_size")
            if configured is not None and (
                not isinstance(configured, (list, tuple)) or len(configured) != 2
                or any(type(block) is not int or block < 1 for block in configured)
            ):
                raise ValueError("invalid quantized weight block size")
            if configured and scale.shape[0] == self.shape[0]:
                configured = (1, configured[1])
            if configured and tuple(math.ceil(n / b) for n, b in zip(self.shape, configured)) == scale.shape:
                self.block = configured
            elif configured and any(n % s for n, s in zip(self.shape, scale.shape)):
                raise ValueError("block scale grid does not match configured weight block size")
            else:
                self.block = [math.ceil(n / s) for n, s in zip(self.shape, scale.shape)]
                if tuple(math.ceil(n / b) for n, b in zip(self.shape, self.block)) != scale.shape:
                    raise ValueError("block scale grid does not cover the weight")
        else:
            raise ValueError("invalid scale shape for quantized weight")

    def __getitem__(self, index):
        rows, columns = index if isinstance(index, tuple) else (index, slice(None))
        weight = self.weight[index].float()
        if self.block is not None:
            scale = _repeat_scale(self.scale, rows, 0, self.block[0], self.shape[0])
            scale = _repeat_scale(scale, columns, 1, self.block[1], self.shape[1])
        elif self.scale.ndim == 1:
            scale = self.scale[(rows, columns)[self.axis]]
            if self.ndim == 2 and self.axis == 0:
                scale = scale[:, None]
        else:
            scale = self.scale
        return weight * _finite(scale)


class ShardStream:
    """Map checkpoint keys and expose tensors only within the open shard's lifetime."""

    def __init__(self, directory, *, mock_pt=False, hf_repo=None, evict_shards=False):
        self.root = Path(directory).resolve(strict=True)
        self.mock_pt = mock_pt
        self.hf_repo = hf_repo
        self.evict_shards = evict_shards
        if hf_repo is not None:
            self.download, self.revision = _hf_source(hf_repo)
            for name in (HF_INDEX, HF_TOKENIZER):
                self.download(name, self.root)
        index = "model.pt.index.json" if mock_pt else HF_INDEX
        index_path = self.root / index
        if not mock_pt and not index_path.exists() and not index_path.is_symlink():
            name = "model.safetensors"
            with _safetensor_reader(_local_file(self.root, name)) as reader:
                weight_map = dict.fromkeys(reader.keys(), name)
            data = json.dumps({"weight_map": weight_map}, sort_keys=True).encode()
        else:
            data = _local_file(self.root, index).read_bytes()
            weight_map = json.loads(data)["weight_map"]
        self.index_sha256 = _digest(data)
        self.weight_map = weight_map
        suffix = ".pt" if mock_pt else ".safetensors"
        if not isinstance(self.weight_map, dict) or not self.weight_map:
            raise ValueError("checkpoint index must map tensor names to shards")
        if any(not isinstance(key, str) or not isinstance(name, str) or not name.endswith(suffix)
               for key, name in self.weight_map.items()):
            raise ValueError("checkpoint index contains invalid tensor or shard names")
        self.shard_names = set(self.weight_map.values())
        if hf_repo is None:
            self.paths = {name: _local_file(self.root, name) for name in self.shard_names}
        elif any(Path(name).name != name or "\\" in name or ":" in name for name in self.shard_names):
            raise ValueError("checkpoint index references a nonlocal shard name")
        self.live = 0
        self.peak = 0
        self.peak_disk = 0
        self.visits = 0
        self.files = {}
        self.staged_bytes_freed = 0
        self.peak_staged_bytes = 0

    @contextmanager
    def _shard_path(self, name, index, total):
        if self.hf_repo is None:
            yield self.paths[name]
            return
        # local_dir bypasses the Hub blob cache. Each lease also removes its download metadata.
        progress = f"shard {index}/{total} {name}"
        if self.evict_shards:
            print(f"{progress} downloading", file=sys.stderr, flush=True)
        directory, size, complete = None, 0, False
        try:
            with TemporaryDirectory(dir=self.root, prefix="shard-") as directory:
                try:
                    path = self.download(name, Path(directory))
                    self.peak_disk = max(self.peak_disk, sum(1 for _ in self.root.glob("shard-*/*.safetensors")))
                    if self.peak_disk != 1:
                        raise RuntimeError("expected exactly one downloaded donor shard on disk")
                    if self.evict_shards:
                        size = path.stat().st_size
                        self.peak_staged_bytes = max(self.peak_staged_bytes, size)
                    yield path
                except BaseException as exc:
                    if self.evict_shards:
                        # A failed transform's traceback can own a mapped tensor on Windows.
                        traceback.clear_frames(exc.__traceback__)
                        if not size:
                            try:
                                size = sum(file.stat().st_size for file in Path(directory).rglob("*")
                                           if file.suffix in (".safetensors", ".incomplete") and file.is_file())
                            except OSError:
                                # Cleanup still has to run if a failed download removed its partial.
                                pass
                    raise
                finally:
                    if self.evict_shards:
                        gc.collect()
            complete = True
        finally:
            if self.evict_shards:
                freed = size if directory is not None and not Path(directory).exists() else 0
                self.staged_bytes_freed += freed
                status = "evicted" if complete else "failed"
                print(f"{progress} {status} staged_bytes_freed={freed} peak_rss_bytes={peak_rss()}",
                      file=sys.stderr, flush=True)

    @contextmanager
    def _open(self, name, path):
        if self.live:
            raise RuntimeError("attempt to load a second donor shard")
        self.live += 1
        self.visits += 1
        self.peak = max(self.peak, self.live)
        try:
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            identity = dict(bytes=path.stat().st_size, sha256=digest)
            if self.files.setdefault(name, identity) != identity:
                raise ValueError(f"donor shard changed between visits: {name}")
            if self.mock_pt:
                state = torch.load(path, map_location="cpu", weights_only=True)
                if not isinstance(state, dict):
                    raise ValueError("mock shard must contain a tensor dictionary")
                yield state.__getitem__
            else:
                with _safetensor_reader(path) as reader:
                    yield reader.get_tensor
        finally:
            self.live -= 1

    def consume(self, transforms, *, read_config, after_shard=None):
        grouped = {}
        for key, transform in transforms.items():
            grouped.setdefault(self.weight_map[key], []).append((key, transform))
        for index, (name, entries) in enumerate(grouped.items(), 1):
            with self._shard_path(name, index, len(grouped)) as path, self._open(name, path) as read:
                try:
                    for key, transform in entries:
                        raw = read(key)
                        try:
                            if not isinstance(raw, torch.Tensor):
                                raise ValueError(f"expected a tensor at {key}")
                            if raw.dtype in (*FP8_WEIGHTS, *INTEGER_WEIGHTS):
                                scale_key = key.removesuffix(".weight") + ".scale"
                                if self.weight_map.get(scale_key) == name:
                                    raw = _ScaledWeight(raw, read(scale_key),
                                                        read_config().get("quantization_config") or {})
                                elif scale_key in self.weight_map:
                                    raise ValueError(f"expected {scale_key} in the same shard as {key}")
                            if isinstance(raw, torch.Tensor) and not raw.is_floating_point():
                                raise ValueError(f"expected a floating-point or scaled tensor at {key}")
                            transform(raw)
                        finally:
                            del raw
                finally:
                    # Release the getter before closing the shard and deleting its backing file.
                    del read
            if after_shard is not None:
                after_shard()

    def receipt(self):
        receipt = dict(
            format="mock_pt" if self.mock_pt else "safetensors", index_sha256=self.index_sha256,
            peak_loaded_shards=self.peak, loaded_shard_count=len(self.files),
            indexed_shard_count=len(self.shard_names), shard_visits=self.visits, shards=self.files,
        )
        if self.hf_repo is not None:
            receipt.update(hf_repo=self.hf_repo, hf_revision=self.revision, peak_disk_shards=self.peak_disk)
        if self.evict_shards:
            receipt.update(evict_shards=True, peak_staged_bytes=self.peak_staged_bytes,
                           staged_bytes_freed=self.staged_bytes_freed, peak_rss_bytes=peak_rss(),
                           leftover_staged_shards=sum(1 for _ in self.root.glob("shard-*/*.safetensors")))
        return receipt


def _lexicon(data):
    config = json.loads(data)
    decoder = _decoder_types(config.get("decoder") or {})
    if "ByteLevel" in decoder:
        family = "gpt2"
    elif decoder & {"Metaspace", "ByteFallback", "Replace"}:
        family = "sentencepiece"
    else:
        raise ValueError("expected GPT-2 ByteLevel or SentencePiece tokenizer.json")
    added = config.get("added_tokens", [])
    special = {item["id"] for item in added if item.get("special")}
    vocab = config["model"]["vocab"]
    entries = list(vocab.items()) if isinstance(vocab, dict) else [
        (entry[0], index) for index, entry in enumerate(vocab)
    ]
    entries.extend((item["content"], item["id"]) for item in added if not item.get("special"))
    spellings = {}
    for token, index in entries:
        if type(index) is not int or index < 0:
            raise ValueError("invalid tokenizer vocabulary index")
        if index in special:
            continue
        spelling = token_bytes(token, family)
        if spelling:
            if index in spellings and spellings[index] != spelling:
                raise ValueError("tokenizer index maps to conflicting byte spellings")
            spellings[index] = spelling
    singles = {}
    for index, spelling in sorted(spellings.items()):
        if len(spelling) == 1:
            singles.setdefault(spelling[0], index)
    if len(singles) != 256:
        raise ValueError("tokenizer must provide one standalone token for every raw byte")
    ids = sorted(spellings)
    return (
        torch.tensor([singles[b] for b in range(256)]),
        torch.tensor(ids),
        torch.tensor([spellings[i][0] for i in ids]),
    )


def _find(keys, suffix, *, required=False):
    candidates = [key for key in keys if key == suffix or key.endswith("." + suffix)]
    if len(candidates) > 1:
        raise ValueError(f"ambiguous checkpoint mapping for {suffix}")
    if not candidates and required:
        raise ValueError(f"checkpoint is missing {suffix}")
    return next(iter(candidates), None)


def _layer_keys(keys, depth):
    deepseek = "embed.weight" in keys
    groups = {}
    for key in keys:
        if (match := LAYER_NUMBER.search(key)) and (not deepseek or key.startswith("layers.")):
            groups.setdefault(int(match[1]), []).append(key)
    if len(groups) < depth:
        raise ValueError("checkpoint has insufficient donor layers")
    for index in sorted(groups)[:depth]:
        group = groups[index]
        candidates = [key for key in group if ".experts." not in key and ".shared_experts." not in key]
        mlp = {name: _find(candidates, f"{name}.weight") for name in MLP_WEIGHTS}
        if not any(mlp.values()):
            mlp = {name: _find(group, f"mlp.shared_experts.{name}.weight") for name in MLP_WEIGHTS}
        if not any(mlp.values()):
            shared = "ffn.shared_experts."
            # DeepSeek's SwiGLU uses w3 for the up branch and w1 for the gate.
            mlp = dict(up_proj=_find(group, shared + "w3.weight") or _find(group, shared + "w1.weight"),
                       down_proj=_find(group, shared + "w2.weight"))
        if not all(mlp.values()):
            raise ValueError(f"checkpoint layer {index} needs paired MLP up/down projections")
        attention = {name: _find(candidates, f"{name}.weight") for name in ATTENTION_WEIGHTS}
        if not any(attention.values()):
            attention = {name: _find(candidates, f"attn.{name}.weight", required=True) for name in MLA_WEIGHTS}
            query = {name: _find(candidates, f"attn.{name}.weight") for name in MLA_QUERY}
            if any(query.values()):
                if not all(query.values()):
                    raise ValueError(f"checkpoint layer {index} needs both low-rank query factors")
                attention.update(query)
        if not all(attention.values()):
            raise ValueError(f"checkpoint layer {index} needs both value and output projections")
        optional = {
            name: key for name in OPTIONAL_WEIGHTS if (key := _find(candidates, f"{name}.weight"))
        }
        if deepseek:
            for name, alias in (("input_layernorm", "attn_norm"), ("post_attention_layernorm", "ffn_norm")):
                key = f"layers.{index}.{alias}.weight"
                if key in group:
                    optional.setdefault(name, key)
        yield {**attention, **mlp, **optional}


def _finite(x):
    if isinstance(x, _ScaledWeight):
        x = x[:]
    x = x.float()
    if not torch.isfinite(x).all():
        raise ValueError("checkpoint contains a nonfinite mapped tensor")
    return x


def _join_projections(chunks, *, axis, shape):
    if shape is None:
        return torch.cat(list(chunks), dim=axis)
    result = torch.empty(shape, dtype=torch.float32)
    start = 0
    for chunk in chunks:
        length = chunk.shape[axis]
        result.narrow(axis, start, length).copy_(chunk)
        start += length
        del chunk
    return result


def _right_project(weight, projection, *, bounded=False):
    if weight.ndim != 2 or weight.shape[1] != projection.shape[0]:
        raise ValueError("donor matrix has an invalid input width")
    chunks = (_finite(weight[i:i + ROW_CHUNK]) @ projection for i in range(0, weight.shape[0], ROW_CHUNK))
    shape = (weight.shape[0], projection.shape[1]) if bounded else None
    return _join_projections(chunks, axis=0, shape=shape)


def _left_project(weight, projection, *, row_start=0, bounded=False):
    if weight.ndim != 2 or weight.shape[0] != row_start + projection.shape[0]:
        raise ValueError("donor matrix has an invalid output width")
    chunks = (projection.T @ _finite(weight[row_start:, i:i + ROW_CHUNK])
              for i in range(0, weight.shape[1], ROW_CHUNK))
    shape = (projection.shape[1], weight.shape[1]) if bounded else None
    return _join_projections(chunks, axis=1, shape=shape)


def _aligned_basis(weight, ids, anchors, reference):
    width = reference.shape[1]
    if weight.shape[1] < width:
        raise ValueError("donor embedding width must be at least the native student width")
    if weight.shape[0] > GRAM_MIN_VOCAB:
        gram = torch.zeros((weight.shape[1], weight.shape[1]), dtype=torch.float32)
        for group in ids.split(ROW_CHUNK):
            rows = _finite(weight[group])
            gram.addmm_(rows.T, rows)
        values, vectors = torch.linalg.eigh(gram)
        basis = vectors[:, -width:].flip((1,)).contiguous()
        singular = values[-width:].flip((0,)).clamp_min_(0).sqrt_()
    else:
        _, singular, right = torch.linalg.svd(anchors, full_matrices=False)
        basis = right[:width].T.contiguous()
        singular = singular[:width]
    u, _, vh = torch.linalg.svd((anchors @ basis).T @ reference, full_matrices=False)
    return basis @ (u @ vh), singular.tolist()


def _sum_heads(weight, head_dim, axis):
    if weight.ndim != 2 or weight.shape[axis] < head_dim or weight.shape[axis] % head_dim:
        raise ValueError("DeepSeek attention weight is incompatible with its shared KV width")
    shape = list(weight.shape)
    shape[axis] = head_dim
    result = torch.zeros(shape, dtype=torch.float32)
    for start in range(0, weight.shape[axis], head_dim):
        span = slice(start, start + head_dim)
        block = weight[span] if axis == 0 else weight[:, span]
        result.add_(_finite(block))
    return result


def _mla_projections(factors, width):
    kv, output_a, output_b = (factors[name] for name in MLA_WEIGHTS)
    if output_a.shape[1] != kv.shape[0] or output_b.shape[1] != output_a.shape[0]:
        raise ValueError("incompatible DeepSeek attention output factors")
    # Express the donor's shared key/value latent in an orthonormal space that
    # contains its projected input. The output map consumes the same coordinates.
    latent, _ = torch.linalg.qr(kv, mode="reduced")
    latent = F.pad(latent, (0, width - latent.shape[1]))
    value = latent.T @ kv
    projections = dict(k_proj=value, v_proj=value, o_proj=(output_b @ output_a) @ latent)
    if "wq_a" in factors:
        query_a, query_b = (factors[name] for name in MLA_QUERY)
        if query_b.shape != (kv.shape[0], query_a.shape[0]):
            raise ValueError("incompatible DeepSeek attention query factors")
        projections["q_proj"] = (latent.T @ query_b) @ query_a
    return projections


def _attention_project(weight, basis, read_config, *, bounded=False):
    query_width, _ = basis.shape
    result = _right_project(weight, basis, bounded=bounded)
    if result.shape[0] != query_width:
        config = read_config()
        heads = config.get("num_attention_heads")
        kv_heads = config.get("num_key_value_heads")
        if (type(heads) is not int or type(kv_heads) is not int or kv_heads < 1
                or heads < kv_heads or heads % kv_heads or query_width % heads
                or result.shape[0] != kv_heads * (query_width // heads)):
            raise ValueError("grouped-query donor needs compatible attention heads in config.json")
        result = result.unflatten(0, (kv_heads, query_width // heads)).repeat_interleave(heads // kv_heads, 0)
        result = result.flatten(0, 1)
    return basis.T @ result


def _shuffle(matrix, rng):
    if rng is None:
        return matrix
    rows = torch.randperm(matrix.shape[0], generator=rng)
    cols = torch.randperm(matrix.shape[1], generator=rng)
    return matrix[rows][:, cols]


def make_student(seed, *, student_dim=32, student_layers=2):
    if type(student_dim) is not int or student_dim not in STUDENT_DIMS:
        raise ValueError(f"student_dim must be one of {STUDENT_DIMS}")
    if type(student_layers) is not int or student_layers not in STUDENT_LAYERS:
        raise ValueError(f"student_layers must be one of {STUDENT_LAYERS}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        student = ImportedSkill(student_dim, student_layers, n_heads=16 if student_dim >= 512 else 4)
    student.core.fixed_eval_geometry = True
    return student


def _spectral_weighted_monarch(module, weight, *, scaled=False, bounded=False):
    graft = graft_dense_to_monarch_blockwise if bounded else graft_dense_to_monarch
    graft(weight, module)
    return CorrectedLinear(module, weight, "spectral4", approximate_spectral=scaled)


def _mlp_kv_mine(up, down, count):
    if up.shape[0] != down.shape[1] or not up.shape[0]:
        raise ValueError("MLP up/down projections do not share their inner dimension")
    importance = up.norm(dim=1) * down.norm(dim=0)
    ids = importance.argsort(descending=True, stable=True)[:count]
    keys = F.pad(up[ids], (0, 0, 0, count - len(ids)))
    values = F.pad(down[:, ids], (0, count - len(ids)))
    return keys, values


def _static_ov_readout(embeddings, projected_head, first_bytes, transport, engram, *, engram_value=None):
    width = embeddings.shape[-1]
    context = embeddings + embeddings @ transport.T
    if engram_value is not None:
        context = context + INITIAL_ALPHA * engram_value
    context = F.layer_norm(context, (width,))
    # Sum probability mass over all distinct vocabulary rows that can emit the same byte.
    # Log reductions keep the conversion stable for high-magnitude donor heads.
    log_mass = torch.full((256, 256), -torch.inf, dtype=torch.float64)
    head_chunks = projected_head.split(ROW_CHUNK) if isinstance(projected_head, torch.Tensor) else projected_head
    for head, leading in zip(head_chunks, first_bytes.split(ROW_CHUNK), strict=True):
        scores = context.double() @ head.double().T
        for byte in leading.unique().tolist():
            log_mass[:, byte] = torch.logaddexp(log_mass[:, byte], scores[:, leading == byte].logsumexp(1))
    if engram is not None:
        log_mass += engram
    return log_mass.log_softmax(-1).float()


@torch.no_grad()
def _transport(student, stream, directory, *, shuffle_seed, use_engram, scratch=None):
    keys = stream.weight_map
    tokenizer = _local_file(directory, HF_TOKENIZER).read_bytes()
    singles, ids, leading = _lexicon(tokenizer)
    deepseek = "embed.weight" in keys
    embed_key = "embed.weight" if deepseek else _find(keys, "embed_tokens.weight", required=True)
    head_key = "head.weight" if "head.weight" in keys else _find(keys, "lm_head.weight")
    config_path = directory / "config.json"
    config = None
    if stream.hf_repo is None:
        config = json.loads(_local_file(directory, "config.json").read_bytes()) if config_path.exists() else {}

    def read_config():
        nonlocal config
        if config is None:
            # Fetch geometry or quantization metadata only when a mapped weight needs it.
            path = stream.download("config.json", directory)
            config = json.loads(path.read_bytes())
        return config

    width = student.readout.in_features
    bounded = stream.evict_shards
    right_project = partial(_right_project, bounded=bounded)
    left_project = partial(_left_project, bounded=bounded)
    transforms = {}
    reduced = {}
    projected_layers = {}
    kv_rows = {}
    head_chunks = []
    rng = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    embedded = {}
    basis = None

    def embed(weight):
        nonlocal basis
        if weight.ndim != 2 or weight.shape[0] <= ids.max().item():
            raise ValueError("embedding tensor is missing tokenizer rows")
        rows = _finite(weight[singles])
        basis, spectrum = _aligned_basis(weight, ids, rows, student.core.emb.weight)
        embedded.update(spectrum=spectrum, input=_shuffle(rows @ basis, rng))

    def read_head(weight):
        if weight.ndim != 2 or weight.shape[0] <= ids.max().item():
            raise ValueError("output head is missing tokenizer rows")
        if scratch is not None and rng is None:
            singleton_rows = torch.searchsorted(ids, singles)
            for chunk_index, group in enumerate(ids.split(ROW_CHUNK)):
                projection = right_project(weight[group], basis)
                base = chunk_index * ROW_CHUNK
                local_rows = singleton_rows - base
                selected = (local_rows >= 0) & (local_rows < len(group))
                native = torch.nonzero(selected).flatten()
                student.readout.weight.index_copy_(0, native, projection[local_rows[native]])
                path = scratch / f"head-{chunk_index}.pt"
                torch.save(projection, path)
                head_chunks.append(path)
            return
        projected = torch.cat([right_project(weight[group], basis) for group in ids.split(ROW_CHUNK)])
        reduced["head"] = _shuffle(projected, rng)

    transforms[head_key or embed_key] = read_head
    if deepseek:
        pos, final_norm, engram_key = (key if key in keys else None
                                       for key in ("embed_positions.weight", "norm.weight", "engram.weight"))
    else:
        pos = _find(keys, "embed_positions.weight")
        final_norm = _find((key for key in keys if not LAYER_NUMBER.search(key)), "norm.weight")
        engram_key = _find(keys, "engram.weight")
    if pos:
        transforms[pos] = lambda weight: reduced.update(pos=right_project(weight[:student.core.max_seq_len], basis))
    if final_norm:
        transforms[final_norm] = lambda weight: reduced.update(norm=basis.square().T @ _finite(weight))
    # None preserves the legacy explicit byte table when older callers omit the option.
    if engram_key and use_engram is not False:
        def read_engram(weight):
            if weight.shape != (256, 256):
                raise ValueError("static Engram must be a 256 by 256 byte logit table")
            reduced["engram"] = _shuffle(_finite(weight).clone(), rng)
        transforms[engram_key] = read_engram

    engram_layers = []
    if use_engram:
        for index in ENGRAM_LAYERS:
            embed_name, value_name = (f"layers.{index}.engram.{kind}.weight" for kind in ("embed", "wkv"))
            if (embed_name in keys) != (value_name in keys):
                raise ValueError(f"incomplete DeepSeek Engram layer {index}")
            if embed_name in keys:
                engram_layers.append((index, embed_name, value_name))
    lookups = None

    def read_lookup(weight, index):
        nonlocal lookups
        if lookups is None:
            config = read_config()
            lookups = engram_rows(tokenizer, config.get("text_config", config), singles)
        if index not in lookups:
            raise ValueError(f"DeepSeek Engram layer {index} is missing from config.json")
        rows, shape = lookups[index]
        if weight.shape != shape:
            raise ValueError(f"invalid DeepSeek Engram embedding shape in layer {index}")
        selected = _finite(weight[rows.flatten()]).reshape(256, -1)
        reduced[index, "engram_embed"] = selected.clone()

    def read_value(weight, index):
        config = read_config()
        text = config.get("text_config", config)
        copies = text.get("hc_mult")
        if type(copies) is not int or copies < 1:
            raise ValueError("DeepSeek Engram config requires a positive hc_mult")
        reduced[index, "engram_value"] = left_project(weight, basis, row_start=copies * basis.shape[0])

    for index, embed_name, value_name in engram_layers:
        transforms[embed_name] = lambda weight, index=index: read_lookup(weight, index)
        transforms[value_name] = lambda weight, index=index: read_value(weight, index)

    layers = list(_layer_keys(keys, len(student.core.layers)))

    def project(weight, name, index):
        if name in ("wkv", "wq_a"):
            return right_project(weight, basis)
        if name == "wo_b":
            return left_project(weight, basis)
        if name in ("wq_b", "wo_a"):
            head_dim = kv_rows.get(index)
            if head_dim is None:
                geometry = read_config()
                head_dim = geometry.get("text_config", geometry).get("head_dim")
                if type(head_dim) is not int or head_dim < 1:
                    raise ValueError("DeepSeek attention factors preceding KV require head_dim in config.json")
            if name == "wq_b":
                return _sum_heads(weight, head_dim, 0) / (weight.shape[0] // head_dim)
            # Each output group consumes replicated values from its local heads.
            return _sum_heads(weight, head_dim, 1)
        if name in ("q_proj", "k_proj", "v_proj"):
            matrix = _attention_project(weight, basis, read_config, bounded=bounded)
        elif name == "o_proj":
            matrix = basis.T @ right_project(weight, basis)
        elif name == "up_proj":
            matrix = right_project(weight, basis)
        elif name == "down_proj":
            matrix = left_project(weight, basis)
        else:
            return basis.square().T @ _finite(weight)
        return _shuffle(matrix, rng)

    for index, layer in enumerate(layers):
        for name, key in layer.items():
            def collect(weight, index=index, name=name):
                projected = project(weight, name, index)
                if name == "wkv":
                    kv_rows[index] = projected.shape[0]
                if scratch is None:
                    projected_layers[index, name] = projected
                else:
                    path = scratch / f"layer-{index}-{name}.pt"
                    torch.save(projected, path)
                    projected_layers[index, name] = path
            transforms[key] = collect

    transport = torch.zeros(width, width)

    def apply_layer(index):
        layer = student.core.layers[index]
        layer_weights = {}
        for name in layers[index]:
            value = projected_layers.pop((index, name))
            if scratch is not None:
                layer_weights[name] = torch.load(value, map_location="cpu", weights_only=True)
                value.unlink()
            else:
                layer_weights[name] = value
        attn = layer.attn
        if "wkv" in layer_weights:
            factors = {name: layer_weights.pop(name) for name in (*MLA_WEIGHTS, *MLA_QUERY) if name in layer_weights}
            for name, projected in _mla_projections(factors, width).items():
                layer_weights[name] = _shuffle(projected, rng)
            del factors
        for part, name in enumerate(("q_proj", "k_proj", "v_proj")):
            if name in layer_weights:
                attn.in_proj_weight[part * width:(part + 1) * width].copy_(layer_weights[name])
        attn.out_proj.weight.copy_(layer_weights["o_proj"])
        for target, name in ((layer.attn_norm, "input_layernorm"), (layer.ffn_norm, "post_attention_layernorm")):
            if name in layer_weights:
                target.weight.copy_(layer_weights[name])

        mined_up, mined_down = _mlp_kv_mine(layer_weights.pop("up_proj"), layer_weights.pop("down_proj"),
                                            layer.ffn.fc1.out_dim)
        layer.ffn.fc1 = _spectral_weighted_monarch(
            layer.ffn.fc1, mined_up, scaled=scratch is not None, bounded=bounded)
        layer.ffn.fc2 = _spectral_weighted_monarch(
            layer.ffn.fc2, mined_down, scaled=scratch is not None, bounded=bounded)
        transport.add_(layer_weights["o_proj"] @ layer_weights["v_proj"] + mined_down @ mined_up)
        del layer_weights, mined_up, mined_down

    layer_index = 0

    def apply_ready_layers():
        nonlocal layer_index
        while layer_index < len(layers) and all((layer_index, name) in projected_layers
                                               for name in layers[layer_index]):
            apply_layer(layer_index)
            layer_index += 1

    if stream.hf_repo is None:
        stream.consume({embed_key: embed}, read_config=read_config)
        stream.consume(transforms, read_config=read_config)
    else:
        def embed_first(weight):
            embed(weight)
            if head_key is None:
                read_head(weight)

        if head_key is None:
            del transforms[embed_key]
        # Finish layers in their original order after the donor mapping closes.
        # Shuffled experiments keep their historical order of random draws.
        stream.consume({embed_key: embed_first, **transforms}, read_config=read_config,
                       after_shard=apply_ready_layers if bounded and rng is None else None)

    student.core.emb.weight.copy_(embedded["input"])
    if "pos" in reduced:
        student.core.pos_emb.weight[:len(reduced["pos"])].copy_(reduced["pos"])
    else:
        student.core.pos_emb.weight.zero_()
    if "norm" in reduced:
        student.core.out_norm.weight.copy_(reduced["norm"])
    # The row positions are tokenizer IDs in ascending order, even across vocab gaps.
    if "head" in reduced:
        student.readout.weight.copy_(reduced["head"][torch.searchsorted(ids, singles)])
    for index in range(layer_index, len(layers)):
        apply_layer(index)
    engram_value = None
    if engram_layers:
        values = []
        for index, _, _ in engram_layers:
            selected = reduced[index, "engram_embed"]
            projection = reduced[index, "engram_value"]
            if selected.shape[1] != projection.shape[1]:
                raise ValueError(f"invalid DeepSeek Engram value geometry in layer {index}")
            values.append(_shuffle(selected @ projection.T, rng))
        engram_value = torch.stack(values).mean(0)
    def read_projected_head():
        for path in head_chunks:
            chunk = torch.load(path, map_location="cpu", weights_only=True)
            if bounded:
                path.unlink()
            yield chunk

    head = reduced["head"] if "head" in reduced else read_projected_head()
    student.static_byte_prior = _static_ov_readout(
        embedded["input"], head, leading, transport / (2 * len(layers)), reduced.get("engram"),
        engram_value=engram_value,
    )
    student.prior_alpha = INITIAL_ALPHA
    return dict(
        tokenizer_sha256=_digest(tokenizer), donor_width=basis.shape[0], donor_vocab_size=len(ids),
        student_width=width, student_vocab_size=256, projected_embedding_singular_values=embedded["spectrum"],
        selected_layers=len(layers), uses_static_engram="engram" in reduced or bool(engram_layers),
        engram_layers=[index for index, _, _ in engram_layers],
        local_files_only=stream.hf_repo is None, trust_remote_code=False,
    )


def assimilate_zero_exec(directory=None, *, hf_repo=None, mock_pt=False, seed=0, shuffle_seed=None,
                         student_dim=32, student_layers=2, use_engram=None, snapshot_quant="fp32",
                         evict_shards=False, staging_dir=None):
    """Initialize and verify a standalone skill from local or streamed HF tensor shards."""
    if (directory is None) == (hf_repo is None) or (hf_repo is not None and mock_pt):
        raise ValueError("choose one donor directory or HF repo; mock PT requires a local directory")
    if snapshot_quant not in SNAPSHOT_QUANTS:
        raise ValueError("unsupported standalone snapshot quantization")
    if evict_shards and hf_repo is None:
        raise ValueError("--evict-shards requires --hf-repo")
    if staging_dir is not None:
        if not evict_shards:
            raise ValueError("--staging-dir requires --evict-shards")
        staging_dir = Path(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
    skill = make_student(seed, student_dim=student_dim, student_layers=student_layers)
    scaled = student_dim >= 512 or student_layers > 6
    source = TemporaryDirectory(prefix="nexus-hf-", dir=staging_dir) if hf_repo is not None else nullcontext(directory)
    with source as root, forbid_donor_forward() as guard:
        projections = TemporaryDirectory(prefix="nexus-projected-", dir=staging_dir) if scaled else nullcontext(None)
        stream = ShardStream(root, mock_pt=mock_pt, hf_repo=hf_repo, evict_shards=evict_shards)
        with projections as scratch:
            details = _transport(skill, stream, stream.root, shuffle_seed=shuffle_seed, use_engram=use_engram,
                                 scratch=Path(scratch) if scratch is not None else None)
        skill.eval()
        archive, checks = verify_skill(skill, snapshot_quant=snapshot_quant)
        receipt = dict(**details, **stream.receipt(), **checks, prior_alpha=skill.prior_alpha,
                       donor_forward_calls=guard.donor_forward_calls, seed=seed, shuffle_seed=shuffle_seed)
        if scaled:
            receipt.update(student_heads=skill.core.layers[0].attn.num_heads, projected_layers_on_disk=True)
        if snapshot_quant != "fp32":
            receipt["snapshot_quant"] = snapshot_quant
        if (stream.live or receipt["peak_loaded_shards"] != 1 or receipt.get("peak_disk_shards", 0) > 1
                or receipt.get("leftover_staged_shards", 0)
                or guard.donor_forward_calls or not exact_skill_receipt(receipt)):
            raise ValueError("shard-stream skill failed exact qualification")
    return archive, receipt


def adapt_skill(skill, raw, *, seed, steps=64):
    """Apply matched byte CE updates with a linearly decaying static-prior blend."""
    if steps < 2 or raw.ndim != 2 or not raw.numel() or not 2 <= raw.shape[1] <= skill.core.max_seq_len:
        raise ValueError("adaptation needs at least two updates and nonempty raw-byte windows")
    if raw.is_floating_point() or raw.is_complex() or (raw < 0).any() or (raw > 255).any():
        raise ValueError("adaptation windows must contain only integer bytes")
    initial = skill.prior_alpha
    rng = torch.Generator().manual_seed(seed)
    schedule = []
    with forbid_donor_forward() as guard:
        skill.train().requires_grad_(True)
        optimizer = torch.optim.AdamW(skill.parameters(), lr=0.004, weight_decay=0.01)
        for step in range(steps):
            skill.prior_alpha = initial * (1.0 - step / (steps - 1))
            schedule.append(skill.prior_alpha)
            rows = torch.randint(len(raw), (min(8, len(raw)),), generator=rng)
            packed = raw[rows].long()
            optimizer.zero_grad(set_to_none=True)
            logits = skill(packed[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), packed[:, 1:].flatten())
            if not math.isfinite(loss.item()):
                raise ValueError("student adaptation produced nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(skill.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        skill.zero_grad(set_to_none=True)
        skill.eval().requires_grad_(False)
        archive, checks = verify_skill(skill)
        if not exact_skill_receipt(checks):
            raise ValueError("adapted student failed exact qualification")
        receipt = dict(**checks, steps=steps, prior_alpha_schedule=schedule,
                       donor_forward_calls=guard.donor_forward_calls, final_ce=float(loss.detach()))
    return archive, receipt
