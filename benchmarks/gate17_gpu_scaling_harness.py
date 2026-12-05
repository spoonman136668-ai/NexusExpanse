"""Bounded raw-byte corpus training and unified-runtime qualification."""
import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate_custody import EpochRun, finish_update, peak_rss, prepare_directory, update
from benchmarks.unified_checks import exactness
from nexus_expanse.training_averages import ParameterEMA, validate_wsd, wsd_multiplier
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.deltanet import DeltaNetMonarchByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.hybrid_backbone import HybridDeltaAttentionCore
from nexus_expanse.jepa import state_hash
from nexus_expanse.muon import DEFAULT_MUON_LR, DEFAULT_MUON_MOMENTUM, MuonAdamW
from nexus_expanse.patching import CompactBigram
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.vicreg import VICReg, forward_with_pre_norm
from nexus_expanse.weight_editing import SKILL_SNAPSHOT_LIMIT, _affine_parameters, restore_skill

DOMAINS = ("math", "code", "prose")
STREAM = "stream"
FOCUS_DOMAINS = ("all", *DOMAINS)
GATE15 = ROOT / "evidence/gate15-hybrid-dev-001.json"
PHASE1 = "57eded620df922f250495dbb7eeaa280630b1881"
DEFAULT_LR = 0.003
LR_SCHEDULES = ("constant", "cosine", "wsd")
TRAIN_DIMS = range(32, 1025, 32)
TRAIN_LAYERS = (2, 4, 6, 8, 12, 16)
TRAIN_HEADS = (4, 8, 16)
MAX_STEPS_PER_EPOCH = 1024
MAX_BATCH_PER_DOMAIN = 32


@dataclass(frozen=True)
class Geometry:
    seed: int
    dim: int
    context: int
    epochs: int
    steps_per_epoch: int
    batch_per_domain: int
    eval_blocks: int
    layers: int = 2
    n_heads: int = 4
    grad_accum: int = 1
    grad_checkpoint: bool = False


SMOKE = Geometry(seed=42, dim=32, context=32, epochs=2, steps_per_epoch=2,
                 batch_per_domain=1, eval_blocks=2)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def positive_lr(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("learning rate must be finite and positive")
    return value


def add_lr_arguments(parser):
    parser.add_argument("--lr", type=positive_lr, default=DEFAULT_LR, help="positive base learning rate")
    parser.add_argument("--lr-schedule", choices=LR_SCHEDULES, default="constant")
    parser.add_argument("--wsd-warmup-frac", type=float, default=0.05)
    parser.add_argument("--wsd-decay-frac", type=float, default=0.20)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.0)


def muon_momentum(text):
    value = float(text)
    if not 0 <= value < 1:
        raise argparse.ArgumentTypeError("Muon momentum must be in [0, 1)")
    return value


def add_optimizer_arguments(parser):
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--muon-lr", type=positive_lr, default=DEFAULT_MUON_LR,
                        help="base rate for Muon matrices (default: 0.02)")
    parser.add_argument("--muon-momentum", type=muon_momentum, default=DEFAULT_MUON_MOMENTUM)


def add_scaling_arguments(parser):
    parser.add_argument("--n-heads", type=int, choices=TRAIN_HEADS,
                        help="attention heads (default 4, or the count in the initial snapshot/skill)")
    parser.add_argument("--boundary-upper-start", type=int, default=-1, help="first boundary-only layer, or -1")
    parser.add_argument("--boundary-mode", choices=("structural",), default="structural")
    parser.add_argument("--boundary-stride-cap", type=int, default=16, help="maximum gap between upper updates")
    parser.add_argument("--lower-dim", type=int, default=0, help="compact byte width (0 keeps the full width)")
    parser.add_argument("--lower-heads", type=int, default=0, help="compact attention heads (0 scales automatically)")
    parser.add_argument("--upper-value-residual", action="store_true", help="blend upper-layer values")
    parser.add_argument("--goldilocks-pool-mult", type=int, default=1, help="candidate multiplier (1 disables selection)")
    parser.add_argument("--goldilocks-low-pct", type=float, default=0.40, help="lower loss-rank fraction")
    parser.add_argument("--goldilocks-high-pct", type=float, default=0.90, help="upper loss-rank fraction")
    parser.add_argument("--grad-accum", type=int, default=1, choices=range(1, 33), metavar="[1..32]",
                        help="micro-batches per optimizer update")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="recompute layer activations during backpropagation")
    parser.add_argument("--keep-last-checkpoint", action="store_true",
                        help="prune superseded epoch checkpoints after their successors verify")
    parser.add_argument("--vicreg-weight", type=float, default=0.0,
                        help="training-only VICReg weight")
    parser.add_argument("--vicreg-var-weight", type=float, default=1.0,
                        help="VICReg variance-floor coefficient")
    parser.add_argument("--vicreg-cov-weight", type=float, default=0.04,
                        help="VICReg off-diagonal covariance coefficient")


def cosine_lr(global_step, total_steps, base_lr):
    """Rate applied to a one-based optimizer update."""
    if global_step == total_steps:
        return 0.1 * base_lr
    warmup = max(1, total_steps // 20)
    if global_step <= warmup:
        return base_lr * (global_step / warmup)
    progress = (global_step - warmup) / (total_steps - warmup)
    return base_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def corpus_paths(directory):
    return {f"{split}_{domain}": directory / f"{domain}-{split}.bin"
            for split in ("train", "eval") for domain in DOMAINS}


def corpus_domains(data, focus_domain="all"):
    if focus_domain != "all":
        return (focus_domain,)
    return (STREAM,) if STREAM in data else DOMAINS


def load_corpora(args):
    fields = {f"{split}_{d}": getattr(args, f"{split}_{d}", None) for split in ("train", "eval") for d in DOMAINS}
    directory = getattr(args, "corpus_dir", None)
    train_file = getattr(args, "train_file", None)
    eval_file = getattr(args, "eval_file", None)
    focus = getattr(args, "focus_domain", "all")
    if args.smoke:
        if any(fields.values()) or directory or train_file or eval_file or focus != "all":
            raise ValueError("the frozen smoke supplies all six input spans")
        code = git("show", f"{PHASE1}:nexus_expanse/substrate.py")
        prose = git("show", f"{PHASE1}:README.md")
        math_data = lambda lo, hi: b"".join(f"{i}+2={i + 2}\n".encode() for i in range(lo, hi))
        train = dict(math=math_data(0, 50), code=code[:384], prose=prose[:384])
        evaluation = dict(math=math_data(70, 90), code=code[-128:], prose=prose[-128:])
    elif train_file or eval_file:
        if not train_file or not eval_file or directory or any(fields.values()) or focus != "all":
            raise ValueError("--train-file and --eval-file must be supplied together and used alone")
        if not train_file.is_file() or not eval_file.is_file():
            raise ValueError("single-stream inputs must be raw byte files")
        if train_file.samefile(eval_file):
            raise ValueError("single-stream train and eval must be distinct files")
        train, evaluation = ({STREAM: path.read_bytes()} for path in (train_file, eval_file))
    else:
        if directory:
            if any(fields.values()):
                raise ValueError("--corpus-dir cannot be combined with explicit domain files")
            fields = corpus_paths(directory)
        if not all(fields.values()):
            raise ValueError("provide separate --train-* and --eval-* files for math, code, and prose")
        train, evaluation = ({d: fields[f"{split}_{d}"].read_bytes() for d in DOMAINS}
                             for split in ("train", "eval"))
    manifest = {}
    for split, data in (("train", train), ("eval", evaluation)):
        if any(len(raw) < 2 for raw in data.values()):
            raise ValueError("every corpus needs at least two raw bytes")
        manifest[split] = {d: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()) for d, raw in data.items()}
    train_hashes = {r["sha256"] for r in manifest["train"].values()}
    eval_hashes = {r["sha256"] for r in manifest["eval"].values()}
    if train_hashes & eval_hashes:
        raise ValueError("train and evaluation corpora contain identical full files")
    return train, evaluation, manifest


def device_for(requested, dtype):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch/device environment")
        if dtype == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("the CUDA device lacks native BF16 support")
    return torch.device(requested)


def selected_backbone(*, use_sdpa=False, skill_backbone=False):
    prior = json.loads(GATE15.read_text())
    if prior["schema"] != "nexus-gate15-hybrid-dev-v1" or prior["status"] not in ("PASS", "MIXED", "FAIL"):
        raise ValueError("invalid Gate 15 evidence")
    if prior["status"] == "PASS":
        if not all((prior["parity"]["passed"], prior["reasoning_bar"], prior["speed_cache_bar"])):
            raise ValueError("Gate 15 PASS is inconsistent with its raw criteria")
        if not use_sdpa and not skill_backbone:
            return "hybrid"
    return "causal_attention_skill" if skill_backbone else "causal_attention_monarch"


def model_for(geometry, backbone, device, *, use_sdpa=False, snapshot_architecture=None):
    torch.manual_seed(geometry.seed)
    common = dict(dim=geometry.dim, n_heads=geometry.n_heads, ffn_mult=2, max_seq_len=geometry.context)
    if snapshot_architecture is not None:
        kind, config = snapshot_architecture["kind"], snapshot_architecture["config"]
        if kind == "attention":
            model = NexusExpanseByteCore(**config, dropout=0.0, enable_skip=False, use_sdpa=use_sdpa)
        elif kind == "hybrid":
            model = HybridDeltaAttentionCore(**config)
        elif kind == "delta":
            model = DeltaNetMonarchByteCore(**config)
        else:
            raise ValueError("unsupported initial snapshot backbone")
    elif backbone == "hybrid":
        model = HybridDeltaAttentionCore(**common)
    else:
        skill_shape = backbone == "causal_attention_skill"
        model = NexusExpanseByteCore(
            **common, n_layers=geometry.layers, dropout=0.0, enable_skip=False, use_sdpa=use_sdpa,
            ffn_kind="dense" if skill_shape else "monarch", untied_readout=skill_shape,
        )
    model.grad_checkpoint = geometry.grad_checkpoint
    return model.to(device)


def read_init_skill(path):
    with path.open("rb") as source:
        payload = source.read(SKILL_SNAPSHOT_LIMIT + 1)
    if not 0 < len(payload) <= SKILL_SNAPSHOT_LIMIT:
        raise ValueError("initial skill is empty or exceeds the snapshot size limit")
    return restore_skill(payload), hashlib.sha256(payload).hexdigest()


def read_init_snapshot(path):
    with path.open("rb") as source:
        payload = source.read(NexusExpanseUnified.SNAPSHOT_LIMIT + 1)
    if not 0 < len(payload) <= NexusExpanseUnified.SNAPSHOT_LIMIT:
        raise ValueError("initial snapshot is empty or exceeds the snapshot size limit")
    return NexusExpanseUnified.restore(payload), hashlib.sha256(payload).hexdigest()


def snapshot_geometry(snapshot, args):
    kind, config = snapshot._config()
    model = snapshot.backbone
    dim, layers = model.dim, len(model.layers)
    if (args.dim is not None and args.dim != dim) or (args.layers is not None and args.layers != layers):
        raise ValueError("initial snapshot width or depth does not match training geometry")
    requested_heads = getattr(args, "n_heads", None)
    if requested_heads is not None and requested_heads != config["n_heads"]:
        raise ValueError("initial snapshot head count does not match training geometry")
    context = snapshot.max_seq_len if args.context is None else args.context
    if context < snapshot.max_seq_len:
        raise ValueError("training context cannot be smaller than the initial snapshot context")
    if kind == "attention":
        dense = config.get("ffn_kind") == "dense"
        untied = config.get("untied_readout", False)
        backbone = ("causal_attention_skill" if dense and untied else "causal_attention_monarch"
                    if not dense and not untied else "causal_attention_snapshot")
    else:
        backbone = kind
    if args.skill_backbone and backbone != "causal_attention_skill":
        raise ValueError("--skill-backbone contradicts the initial snapshot backbone")
    if args.use_sdpa and kind != "attention":
        raise ValueError("--use-sdpa requires an attention snapshot backbone")
    if "max_seq_len" in config:
        config["max_seq_len"] = context
    if "schedule" in config:
        config["schedule"] = list(config["schedule"])
    return dim, layers, context, backbone, dict(kind=kind, config=config)


@torch.no_grad()
def initialize_from_snapshot(model, snapshot):
    state = snapshot.backbone.state_dict()
    if "pos_emb.weight" in state:
        source = state["pos_emb.weight"]
        target = model.pos_emb.weight
        if target.shape[0] < source.shape[0] or target.shape[1:] != source.shape[1:]:
            raise ValueError("initial snapshot position embeddings do not match training geometry")
        target[:len(source)].copy_(source)
        state["pos_emb.weight"] = target
    add_boundary = (getattr(model, "boundary_gate", None) is not None
                    and getattr(snapshot.backbone, "boundary_gate", None) is None)
    missing = {"boundary_gate"} if add_boundary else set()
    if getattr(model, "v_res_logit", None) is not None and "v_res_logit" not in state:
        missing.add("v_res_logit")
    initialized = model.load_state_dict(state, strict=not missing)
    if initialized.unexpected_keys or set(initialized.missing_keys) != missing:
        raise ValueError("initial snapshot tensors do not match training geometry")


@torch.no_grad()
def initialize_from_skill(model, skill):
    if model.dim != skill.readout.in_features or len(model.layers) != len(skill.core.layers):
        raise ValueError("initial skill width or depth does not match training geometry")
    # Materialize each correction once into the native affine layout.
    target = model.state_dict()
    for name, tensor in skill.core.state_dict().items():
        if ".ffn.fc1." in name or ".ffn.fc2." in name:
            continue
        if name == "pos_emb.weight":
            length = min(len(tensor), len(target[name]))
            target[name][:length].copy_(tensor[:length])
        else:
            target[name].copy_(tensor)
    model.readout.weight.copy_(skill.readout.weight)
    for layer, imported in zip(model.layers, skill.core.layers, strict=True):
        for name in ("fc1", "fc2"):
            weight, bias = _affine_parameters(getattr(imported.ffn, name))
            native = getattr(layer.ffn, name)
            native.weight.copy_(weight)
            if bias is None:
                native.bias.zero_()
            else:
                native.bias.copy_(bias)


def block_count(data, context):
    return (len(data) - 2) // context + 1


def shuffled_index(index, count, seed):
    # An affine bijection uses bounded memory even for very large input files.
    cycle, item = divmod(index, count)
    rng = random.Random(f"{seed}:{cycle}")
    offset = rng.randrange(count)
    stride = rng.randrange(1, count + 1)
    while math.gcd(stride, count) != 1:
        stride = stride % count + 1
    return (offset + stride * item) % count


def make_batch(rows, context, device):
    chunks = [data[index * context:index * context + context + 1] for data, index in rows]
    batch = torch.zeros((len(rows), context + 1), dtype=torch.long)
    lengths = torch.tensor([len(chunk) - 1 for chunk in chunks])
    for i, chunk in enumerate(chunks):
        batch[i, :len(chunk)] = torch.tensor(list(chunk))
    keep = torch.arange(context)[None, :] < lengths[:, None]
    return batch.to(device), keep.to(device), int(lengths.sum())


def training_rows(data, geometry, step, *, focus_domain="all"):
    rows = []
    batch_size = geometry.batch_per_domain * (len(DOMAINS) if focus_domain != "all" else 1)
    for domain in corpus_domains(data, focus_domain):
        i = 0 if domain == STREAM else DOMAINS.index(domain)
        raw = data[domain]
        count = block_count(raw, geometry.context)
        start = step * batch_size
        rows.extend((raw, shuffled_index(j, count, geometry.seed + i))
                    for j in range(start, start + batch_size))
    return rows



def goldilocks_groups(data, geometry, focus_domain):
    domains = corpus_domains(data, focus_domain)
    if len(domains) == 1:
        budget = geometry.batch_per_domain * (len(DOMAINS) if focus_domain != "all" else 1)
        return ((domains[0], budget),)
    # Retain the global batch size and reserve at most 15% actual math bytes.
    # Full blocks have a fixed byte count; a domain shorter than one context
    # uses its actual length. This is also conservative for target bytes.
    if len(data["math"]) * 100 > 15 * sum(map(len, data.values())):
        raise ValueError("Goldilocks generalist training exceeds the 15% math corpus byte cap")
    total = len(domains) * geometry.batch_per_domain
    nonmath = tuple(domain for domain in domains if domain != "math")
    byte_lengths = {domain: min(geometry.context + 1, len(data[domain])) for domain in domains}
    smallest = min(byte_lengths[domain] - 1 for domain in nonmath)
    math_size = byte_lengths["math"] - 1
    math_budget = min(15 * total // 100, 15 * total * smallest // (85 * math_size + 15 * smallest))
    each, surplus = divmod(total - math_budget, len(nonmath))
    quotas = [(domain, each + (index < surplus)) for index, domain in enumerate(nonmath)]
    return tuple((name, size) for name, size in [("math", math_budget), *quotas] if size)


def select_training_rows(model, data, geometry, step, groups, policy, dtype, device):
    rows = []
    for domain, blocks in groups:
        raw = data[domain]
        count = max(1, (len(raw) - 1) // geometry.context) if len(groups) > 1 else block_count(raw, geometry.context)
        seed = geometry.seed + (0 if domain == STREAM else DOMAINS.index(domain))
        candidates = blocks * policy.pool_mult
        start = step * candidates
        rows.extend((raw, shuffled_index(index, count, seed)) for index in range(start, start + candidates))
    batch, keep, _ = make_batch(rows, geometry.context, device)
    scores = policy.score(model, batch, keep, bf16=dtype == "bf16")
    selected = policy.select(scores, [size for _, size in groups])
    return [rows[index] for index in selected.tolist()]


def loss_for(model, batch, keep, dtype, device, *, reduction="mean", prior=None, alpha=0.0, vicreg=None):
    regularize = vicreg is not None and vicreg.weight and model.training
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=dtype == "bf16"):
        if regularize:
            outputs, hidden = forward_with_pre_norm(model, batch[:, :-1])
            out = outputs[0]
        else:
            out = model.forward_neural(batch[:, :-1])[0]
        if alpha:
            log_native = out[keep].float().log_softmax(-1) + math.log1p(-alpha)
            log_prior = prior[batch[:, :-1][keep]] + math.log(alpha)
            loss = F.nll_loss(torch.logaddexp(log_native, log_prior), batch[:, 1:][keep], reduction=reduction)
        else:
            loss = F.cross_entropy(out[keep], batch[:, 1:][keep], reduction=reduction)
    if regularize:
        penalty = vicreg.penalty(hidden, keep)
        loss = loss + (penalty * keep.sum() if reduction == "sum" else penalty)
    return loss


def accumulated_update(model, optimizer, microbatches, geometry, dtype, device, *, prior=None, alpha=0.0, vicreg=None):
    def target_count(rows):
        return sum(min(geometry.context, len(raw) - block*geometry.context - 1) for raw, block in rows)

    total = sum(map(target_count, microbatches))
    summed_loss = 0.0
    for rows in microbatches:
        batch, keep, _ = make_batch(rows, geometry.context, device)
        loss = loss_for(model, batch, keep, dtype, device, reduction="sum", prior=prior, alpha=alpha, vicreg=vicreg)
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite training loss")
        (loss / total).backward()
        summed_loss += float(loss.detach())
    finish_update(model, optimizer)
    return summed_loss / total, total


def vram(device):
    if device.type != "cuda":
        return dict(peak_cuda_allocated_bytes=None, peak_cuda_reserved_bytes=None)
    return dict(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))


def build_unified(model, train, *, focus_domain="all"):
    """Build the CPU runtime with the Gate 17 fitted compact and episodic inputs."""
    counts = np.zeros((256, 256), dtype="<u4")
    examples = [train[d][:512] for d in corpus_domains(train, focus_domain)]
    for raw in examples:
        b = np.frombuffer(raw, dtype=np.uint8)
        np.add.at(counts, (b[:-1], b[1:]), 1)
    # Transfer the same trained neural state into the CPU FP32 runtime.
    unified = NexusExpanseUnified(model.cpu(), CompactBigram.from_dense(counts))
    for raw in examples:
        for i in range(1, len(raw)):
            unified.episodic.observe_transition(raw[max(0, i - 8):i], raw[i])
    return unified


@torch.inference_mode()
def cold_evaluate(path, args, geometry, backbone, train, evaluation, device, *, snapshot_architecture=None):
    start = time.perf_counter()
    architecture = {} if snapshot_architecture is None else dict(snapshot_architecture=snapshot_architecture)
    geometry = replace(geometry, grad_checkpoint=False)
    model = model_for(geometry, backbone, device, use_sdpa=args.use_sdpa, **architecture).eval()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    if not args.use_sdpa:
        del state
    restored = state_hash(model)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - start
    if args.dtype == "bf16":
        torch.backends.mha.set_fastpath_enabled(False)
    per_domain = {}
    for domain in corpus_domains(evaluation):
        data = evaluation[domain]
        n = min(geometry.eval_blocks, block_count(data, geometry.context))
        elapsed = time.perf_counter()
        total_bytes = 0
        total_loss = 0.0
        for i in range(0, n, geometry.batch_per_domain):
            batch, keep, valid = make_batch([(data, j) for j in range(i, min(n, i + geometry.batch_per_domain))],
                                            geometry.context, device)
            total_loss += float(loss_for(model, batch, keep, args.dtype, device, reduction="sum"))
            total_bytes += valid
        elapsed = time.perf_counter() - elapsed
        per_domain[domain] = dict(blocks=n, target_bytes=total_bytes, bpb=total_loss / (math.log(2) * total_bytes),
                                  wall_seconds=elapsed, bytes_per_second=total_bytes / elapsed)
    gpu = vram(device)
    torch.backends.mha.set_fastpath_enabled(True)

    if args.use_sdpa:
        # The CPU unified runtime uses the legacy cache's exact reference geometry.
        del model
        model = model_for(geometry, backbone, torch.device("cpu"), **architecture).eval()
        model.load_state_dict(state)
    unified = build_unified(model, train, focus_domain=args.focus_domain)
    parity_domain = corpus_domains(evaluation, args.focus_domain)[-1]
    raw = evaluation[parity_domain][:min(32, geometry.context)]
    checkpoint = unified.snapshot()
    parity = exactness(unified, NexusExpanseUnified.restore(checkpoint), raw)
    if any(parity.values()):
        raise ValueError(f"CPU unified inference failed exact prefix/streaming checks: {parity}")
    return dict(state_hash=restored, restore_seconds=load_seconds, peak_rss_bytes=peak_rss(),
                worker_pid=os.getpid(), validation=per_domain, parity=parity,
                unified_initial_serialized_bytes=len(checkpoint), parity_bytes=len(raw), **gpu)


def experiment_identity(args, geometry, backbone, manifest, device, *, init_skill_sha256=None,
                        init_snapshot_sha256=None, snapshot_architecture=None):
    if git("status", "--porcelain"):
        raise ValueError("train from a clean committed checkout")
    cuda = None if device.type == "cpu" else dict(
        name=torch.cuda.get_device_name(device), capability=list(torch.cuda.get_device_capability(device)),
        runtime=torch.version.cuda,
    )
    identity = dict(source_sha=git("rev-parse", "HEAD").decode().strip(),
                tree=git("rev-parse", "HEAD^{tree}").decode().strip(), gate15_sha256=digest(GATE15),
                backbone=backbone, corpora=manifest, geometry=asdict(geometry), smoke=args.smoke,
                dtype=args.dtype, device=device.type, cuda=cuda, threads=torch.get_num_threads(),
                platform=platform.platform(), torch=str(torch.__version__), numpy=np.__version__,
                python=sys.version)
    if args.use_sdpa:
        identity["use_sdpa"] = True
    if backbone == "causal_attention_skill":
        identity["skill_backbone"] = True
    if init_skill_sha256 is not None:
        identity["init_skill_sha256"] = init_skill_sha256
    if init_snapshot_sha256 is not None:
        identity["init_snapshot_sha256"] = init_snapshot_sha256
    if snapshot_architecture is not None:
        identity["snapshot_architecture"] = snapshot_architecture
    # The legacy identity already means a constant rate of 0.003.
    if args.lr != DEFAULT_LR or args.lr_schedule != "constant":
        identity.update(lr=args.lr, lr_schedule=args.lr_schedule)
    if args.lr_schedule == "wsd":
        identity.update(wsd_warmup_frac=args.wsd_warmup_frac, wsd_decay_frac=args.wsd_decay_frac,
                        min_lr_ratio=args.min_lr_ratio)
    if args.ema_decay:
        identity["ema_decay"] = args.ema_decay
    if args.optimizer == "muon":
        identity.update(optimizer="muon", muon_lr=args.muon_lr, muon_momentum=args.muon_momentum)
    if args.focus_domain != "all":
        identity["focus_domain"] = args.focus_domain
    if args.keep_last_checkpoint:
        identity["keep_last_checkpoint"] = True
    if args.vicreg.weight:
        identity["vicreg"] = asdict(args.vicreg)
    goldilocks = getattr(args, "goldilocks", None)
    if goldilocks is not None and goldilocks.pool_mult > 1:
        identity["goldilocks"] = asdict(goldilocks)
    return identity


def run_slice(spec, args, geometry, backbone, train, device, argv, *, skill=None, initial_snapshot=None, guard):
    options = dict(snapshot_architecture=spec.identity.get("snapshot_architecture"))
    model = model_for(geometry, backbone, torch.device("cpu") if skill is not None or initial_snapshot is not None else device,
                      use_sdpa=args.use_sdpa, **options)
    prior = None
    prior_alpha = 0.0
    if skill is not None:
        initialize_from_skill(model, skill)
        model.to(device)
        if skill.prior_alpha:
            prior = skill.static_byte_prior.to(device)
            prior_alpha = skill.prior_alpha
    if initial_snapshot is not None:
        initialize_from_snapshot(model, initial_snapshot)
        model.to(device)
    if args.optimizer == "muon":
        optimizer = MuonAdamW(model, lr=args.lr, muon_lr=args.muon_lr, momentum=args.muon_momentum)
        optimizer_rates = ((optimizer.adamw, args.lr), (optimizer.muon, args.muon_lr))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
        optimizer_rates = ((optimizer, args.lr),)
    scheduled = args.lr_schedule != "constant"
    ema = ParameterEMA(model, args.ema_decay) if args.ema_decay else None
    total_steps = geometry.epochs * geometry.steps_per_epoch
    epoch_trace = {}
    cold_report = {}
    goldilocks = getattr(args, "goldilocks", None)
    groups = (goldilocks_groups(train, geometry, args.focus_domain)
              if goldilocks is not None and goldilocks.pool_mult > 1 else None)

    def epoch(number):
        epoch_bytes = 0
        start_hash = state_hash(model)
        first = (number - 1) * geometry.steps_per_epoch
        steps = sorted({int(state["step"]) for part, _ in optimizer_rates for state in part.state.values()})
        if steps != ([first] if first else []):
            raise ValueError("optimizer step counter does not match the epoch cursor")
        losses = []
        alphas = []
        rates = []
        muon_rates = []
        for index in range(first, first + geometry.steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            if scheduled:
                for part, base_lr in optimizer_rates:
                    if args.lr_schedule == "wsd":
                        lr = base_lr * wsd_multiplier(index + 1, total_steps, args.wsd_warmup_frac,
                                                      args.wsd_decay_frac, args.min_lr_ratio)
                    else:
                        lr = cosine_lr(index + 1, total_steps, base_lr)
                    for group in part.param_groups:
                        group["lr"] = lr
                    (rates if part is optimizer_rates[0][0] else muon_rates).append(lr)
            remaining = geometry.steps_per_epoch - 1 - index
            alpha = prior_alpha * remaining / (geometry.steps_per_epoch - 1) if number == 1 and remaining > 0 else 0.0
            alphas.append(alpha)
            first_micro = index * geometry.grad_accum
            indices = range(first_micro, first_micro + geometry.grad_accum)
            if groups is None:
                microbatches = [training_rows(train, geometry, micro, focus_domain=args.focus_domain)
                                for micro in indices]
            else:
                microbatches = [select_training_rows(model, train, geometry, micro, groups, goldilocks, args.dtype,
                                                      device) for micro in indices]
            if geometry.grad_accum == 1:
                batch, keep, valid = make_batch(microbatches[0], geometry.context, device)
                loss = update(model, optimizer, loss_for(model, batch, keep, args.dtype, device,
                                                         prior=prior, alpha=alpha, vicreg=args.vicreg))
            else:
                loss, valid = accumulated_update(model, optimizer, microbatches, geometry, args.dtype, device,
                                                 prior=prior, alpha=alpha, vicreg=args.vicreg)
            if ema is not None:
                ema.update()
            losses.append(loss)
            epoch_bytes += valid
        epoch_trace.update(target_bytes=epoch_bytes, start_model_hash=start_hash,
                           end_model_hash=state_hash(model), optimizer_steps_at_start=first)
        if skill is not None:
            epoch_trace["prior_alpha_schedule"] = alphas
        if scheduled:
            epoch_trace["learning_rates"] = rates
            if muon_rates:
                epoch_trace["muon_learning_rates"] = muon_rates
        if groups is not None:
            epoch_trace["goldilocks_gradient_blocks"] = dict(groups)
            epoch_trace["goldilocks_candidates"] = sum(size for _, size in groups) * goldilocks.pool_mult
        return losses

    def metrics(number, seconds):
        return dict(epoch_trace, bytes_per_second=epoch_trace["target_bytes"] / seconds,
                    worker_pid=os.getpid(), **vram(device))

    def cold(path):
        if device.type == "cuda":
            # Release training tensors before the fresh evaluator uses the device.
            model.cpu()
            for part, _ in optimizer_rates:
                part.state.clear()
                part.param_groups.clear()
            torch.cuda.empty_cache()
        command = [sys.executable, __file__, *argv, "--cold", str(path)]
        if initial_snapshot is not None:
            command.extend(("--cold-init-snapshot-sha256", spec.identity["init_snapshot_sha256"]))
        result = subprocess.check_output(command, text=True)
        cold_report.update(json.loads(result))
        if cold_report["worker_pid"] == os.getpid():
            raise ValueError("restoration did not use a fresh process")
        return cold_report["state_hash"], cold_report["restore_seconds"], cold_report["peak_rss_bytes"]

    record = spec.advance(model, optimizer, args.epoch_limit, epoch, cold,
                          lambda: dict(fresh_evaluation=cold_report, donor_forward_calls=guard.donor_forward_calls),
                          state_hash(model),
                          epoch_metrics=metrics, ema=ema)
    if record:
        print(json.dumps(dict(completed_epochs=len(record["epochs"]), target_bytes=sum(
            r["telemetry"]["target_bytes"] for r in record["epochs"]), cold_equal=record["cold_equal"],
            parity=record["fresh_evaluation"]["parity"])))


def emit_smoke(spec, args, device, dest):
    if not args.smoke or device.type != "cpu" or args.dtype != "fp32":
        raise ValueError("smoke evidence requires the frozen CPU FP32 profile")
    report = spec.read()
    epochs = report["epochs"]
    workers = [r["telemetry"]["worker_pid"] for r in epochs]
    if len(epochs) != 2 or len(set(workers)) != 2:
        raise ValueError("qualification requires two separate one-epoch training invocations")
    first, second = [r["telemetry"] for r in epochs]
    if (first["end_model_hash"] != second["start_model_hash"]
            or second["optimizer_steps_at_start"] != SMOKE.steps_per_epoch
            or second["end_model_hash"] != report["final_hash"]):
        raise ValueError("restarted weights or optimizer could not be verified")
    if report["fresh_evaluation"]["worker_pid"] in workers or any(report["fresh_evaluation"]["parity"].values()):
        raise ValueError("fresh-process evaluation or exact parity did not qualify")
    atomic(dest, dict(schema="nexus-gate17-harness-smoke-dev-v1", qualification=f"{platform.system().upper()}_CPU_FP32_SMOKE",
                      status="PASS", train_workers=workers, exact_resume=True, **report))
    print(json.dumps(dict(status="PASS", cold_equal=report["cold_equal"],
                          parity=report["fresh_evaluation"]["parity"])))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--use-sdpa", action="store_true")
    initial = p.add_mutually_exclusive_group()
    initial.add_argument("--init-skill", type=Path, help="initialize from a local standalone byte skill")
    initial.add_argument("--init-snapshot", type=Path, help="initialize neural weights from a unified snapshot")
    p.add_argument("--layers", type=int, choices=TRAIN_LAYERS)
    p.add_argument("--skill-backbone", action="store_true", help="use dense FFNs and an untied readout from scratch")
    p.add_argument("--epoch-limit", type=int, default=1, choices=range(1, 9))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dim", type=int, choices=TRAIN_DIMS, metavar="{32,64,...,1024}")
    p.add_argument("--context", type=int)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=32)
    p.add_argument("--batch-per-domain", type=int, default=2)
    p.add_argument("--eval-blocks", type=int, default=16)
    add_lr_arguments(p)
    add_optimizer_arguments(p)
    add_scaling_arguments(p)
    p.add_argument("--focus-domain", choices=FOCUS_DOMAINS, default="all")
    p.add_argument("--corpus-dir", type=Path)
    p.add_argument("--train-file", type=Path)
    p.add_argument("--eval-file", type=Path)
    for split in ("train", "eval"):
        for domain in DOMAINS:
            p.add_argument(f"--{split}-{domain}", type=Path)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--until-complete", action="store_true",
                        help="run bounded slices in the foreground until the final verified receipt")
    action.add_argument("--smoke-evidence", type=Path)
    action.add_argument("--cold", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--cold-init-snapshot-sha256", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    from nexus_expanse.goldilocks import Goldilocks

    try:
        args.goldilocks = Goldilocks(args.goldilocks_pool_mult, args.goldilocks_low_pct, args.goldilocks_high_pct)
        if args.smoke and (args.goldilocks.pool_mult != 1 or args.upper_value_residual):
            raise ValueError("the frozen smoke profile uses the original boundary and sampling options")
        validate_wsd(args.wsd_warmup_frac, args.wsd_decay_frac, args.min_lr_ratio)
    except ValueError as exc:
        p.error(str(exc))
    if not 0 <= args.ema_decay < 1:
        p.error("EMA decay must be in [0, 1)")
    if args.smoke and args.ema_decay:
        p.error("the frozen smoke profile uses disabled EMA")
    try:
        args.vicreg = VICReg(args.vicreg_weight, args.vicreg_var_weight, args.vicreg_cov_weight)
    except ValueError as exc:
        p.error(str(exc))
    if args.smoke and args.vicreg.weight:
        p.error("the frozen smoke profile uses unregularized training")
    if args.smoke and (args.lr != DEFAULT_LR or args.lr_schedule != "constant" or args.optimizer != "adamw"):
        p.error("the frozen smoke profile uses its original constant learning rate")
    if args.smoke and (args.n_heads not in (None, 4) or args.grad_accum != 1 or args.grad_checkpoint):
        p.error("the frozen smoke profile uses its original head count and update geometry")
    # Set CUDA's deterministic cuBLAS configuration before initializing CUDA.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    geometry = SMOKE if args.smoke else Geometry(
        args.seed, args.dim or 64, args.context if args.context is not None else 128,
        args.epochs, args.steps_per_epoch, args.batch_per_domain,
        args.eval_blocks, args.layers or 2, args.n_heads or 4, args.grad_accum, args.grad_checkpoint,
    )
    max_context = 4096 if args.use_sdpa else 512
    if not ((args.init_snapshot or 8 <= geometry.context <= max_context) and 1 <= geometry.epochs <= 5000
            and 1 <= geometry.steps_per_epoch <= MAX_STEPS_PER_EPOCH
            and 1 <= geometry.batch_per_domain <= MAX_BATCH_PER_DOMAIN
            and 1 <= geometry.eval_blocks <= 128):
        p.error("invalid context, epoch, step, batch or evaluation size")
    if args.until_complete:
        # Keep the foreground parent free of any CUDA context or corpus buffers.
        directory = prepare_directory(args.directory, ROOT)
        child = [sys.executable, __file__, *(arg for arg in argv if arg != "--until-complete")]
        for _ in range(geometry.epochs):
            subprocess.run(child, check=True)
            if (directory / "gate17.json").exists():
                return
        raise RuntimeError("bounded slices ended without a final receipt")
    with forbid_donor_forward() as guard:
        try:
            if args.smoke and (args.init_skill or args.init_snapshot or args.layers or args.skill_backbone):
                raise ValueError("the frozen smoke profile uses its original training architecture")
            device = device_for(args.device, args.dtype)
            train, evaluation, manifest = load_corpora(args)
            skill, skill_sha = read_init_skill(args.init_skill) if args.init_skill else (None, None)
            snapshot, snapshot_sha = read_init_snapshot(args.init_snapshot) if args.init_snapshot else (None, None)
            if args.cold_init_snapshot_sha256 is not None and snapshot_sha != args.cold_init_snapshot_sha256:
                raise ValueError("initial snapshot SHA-256 changed before cold evaluation")
            if skill is not None:
                skill_heads = skill.core.layers[0].attn.num_heads
                if args.n_heads is not None and args.n_heads != skill_heads:
                    raise ValueError("initial skill head count does not match training geometry")
                geometry = replace(geometry, n_heads=skill_heads)
                if args.layers is None:
                    geometry = replace(geometry, layers=len(skill.core.layers))
                if geometry.layers not in TRAIN_LAYERS:
                    raise ValueError(f"initial skill depth must be one of {TRAIN_LAYERS}")
                if geometry.dim != skill.readout.in_features or geometry.layers != len(skill.core.layers):
                    raise ValueError("initial skill width or depth does not match training geometry")
            architecture = None
            if snapshot is not None:
                dim, layers, context, backbone, architecture = snapshot_geometry(snapshot, args)
                if not min(8, snapshot.max_seq_len) <= context <= max(4096, snapshot.max_seq_len):
                    raise ValueError("invalid context for snapshot fine-tuning")
                geometry = replace(geometry, dim=dim, layers=layers, context=context,
                                   n_heads=architecture["config"]["n_heads"])
                if architecture["kind"] == "attention" and context > 512:
                    args.use_sdpa = True
            else:
                backbone = selected_backbone(use_sdpa=args.use_sdpa, skill_backbone=bool(skill or args.skill_backbone))
        except (ValueError, OSError) as exc:
            p.error(str(exc))

        if args.lower_dim or args.lower_heads:
            from nexus_expanse.boundary_compute import lower_geometry

            try:
                heads = lower_geometry(geometry.dim, geometry.n_heads, args.boundary_upper_start,
                                       args.lower_dim, args.lower_heads)
                if snapshot is not None and (architecture["config"].get("lower_dim") != args.lower_dim
                                             or architecture["config"].get("lower_heads") != heads):
                    raise ValueError("lower options contradict the initial snapshot")
            except ValueError as exc:
                p.error(str(exc))
        if args.boundary_upper_start != -1:
            if not (0 <= args.boundary_upper_start < geometry.layers and 1 <= args.boundary_stride_cap <= 4096):
                p.error("invalid boundary upper-layer index or stride cap")
            if skill is not None or args.smoke:
                p.error("boundary compute requires attention training without a standalone skill or smoke mode")
            options = dict(boundary_upper_start=args.boundary_upper_start, boundary_mode=args.boundary_mode,
                           boundary_stride_cap=args.boundary_stride_cap)
            if args.lower_dim:
                options.update(lower_dim=args.lower_dim, lower_heads=heads)
            if snapshot is None:
                backbone = "causal_attention_skill" if args.skill_backbone else "causal_attention_monarch"
                config = dict(dim=geometry.dim, n_layers=geometry.layers, n_heads=geometry.n_heads,
                              ffn_mult=2, max_seq_len=geometry.context)
                if args.skill_backbone:
                    config.update(ffn_kind="dense", untied_readout=True)
                architecture = dict(kind="attention", config=config)
            if architecture["kind"] != "attention":
                p.error("boundary compute requires the attention backbone")
            config = architecture["config"]
            if "boundary_upper_start" in config and any(config[key] != value for key, value in options.items()):
                p.error("boundary options contradict the initial snapshot")
            config.update(options)
        if args.upper_value_residual:
            if (architecture is None or architecture["kind"] != "attention"
                    or not 0 <= architecture["config"].get("boundary_upper_start", -1) < geometry.layers - 1):
                p.error("--upper-value-residual requires at least two boundary layers")
            architecture["config"]["upper_value_residual"] = True
        if args.goldilocks.pool_mult > 1:
            try:
                for _, blocks in goldilocks_groups(train, geometry, args.focus_domain):
                    args.goldilocks.band(blocks)
            except ValueError as exc:
                p.error(str(exc))
        if geometry.dim % geometry.n_heads:
            p.error("training dimension must be divisible by the head count")
        if snapshot is None and backbone == "hybrid" and geometry.layers != 2:
            p.error("select --skill-backbone or --use-sdpa for a different layer depth")
        if args.cold:
            options = {} if architecture is None else dict(snapshot_architecture=architecture)
            result = cold_evaluate(args.cold, args, geometry, backbone, train, evaluation, device, **options)
            print(json.dumps(dict(result, donor_forward_calls=guard.donor_forward_calls), allow_nan=False))
            return
        directory = prepare_directory(args.directory, ROOT)
        ident = experiment_identity(args, geometry, backbone, manifest, device, init_skill_sha256=skill_sha,
                                    init_snapshot_sha256=snapshot_sha, snapshot_architecture=architecture)
        spec = EpochRun(directory, "gate17", ident, geometry.epochs, geometry.steps_per_epoch, device=device)
        if args.smoke_evidence:
            emit_smoke(spec, args, device, args.smoke_evidence)
        else:
            options = {} if snapshot is None else dict(initial_snapshot=snapshot)
            run_slice(spec, args, geometry, backbone, train, device, argv, skill=skill, guard=guard, **options)


if __name__ == "__main__":
    main()
