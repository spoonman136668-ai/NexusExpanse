"""Local-only frozen-backbone Phase 93/94 qualification candidate."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import torch
from torch.nn import functional as F

from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import read_snapshot
from nexus_expanse.stem_spec_brake import (
    StemHead, attach_head, decode, fit_calibration, freeze_for_head, observe,
)
from nexus_expanse.unified import NexusExpanseUnified


def sha(data):
    return hashlib.sha256(data).hexdigest()


def base_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith("stem_head."):
            digest.update(name.encode())
            digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def read_splits(paths, limit=None):
    result = []
    windows = set()
    for path in paths:
        raw = Path(path).read_bytes()
        data = raw if limit is None else raw[:limit]
        if len(data) < 32:
            raise ValueError("each source needs at least 32 bytes")
        new = {data[i:i + 32] for i in range(len(data) - 31)}
        if windows.intersection(new):
            raise ValueError("shared 32-byte windows between selected streams")
        windows.update(new)
        result.append((data, {"source_sha256": sha(raw), "scored_sha256": sha(data),
                              "source_bytes": len(raw), "scored_bytes": len(data)}))
    return result


@torch.no_grad()
def collect(model, data, deadline=None):
    cache = model.new_kv_cache(fast_kv_cache=True)
    features, final, rms, labels = [], [], [], []
    for byte, label in zip(data, data[1:]):
        if deadline is not None and time.monotonic() >= deadline:
            break
        lower, logits, residual = observe(cache, byte)
        features.append(lower.detach().float())
        final.append(logits.detach().float())
        rms.append(residual.detach().float())
        labels.append(label)
    if not labels:
        raise ValueError("no training examples collected")
    return (torch.stack(features), torch.stack(final), torch.stack(rms),
            torch.tensor(labels, device=model.emb.weight.device))


def check_training_manifest(path, training, source_sha256):
    """Fail closed on missing byte accounting; manifest remains caller-supplied evidence."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    counts = manifest.get("domain_bytes")
    required = {"prose", "code", "instruction", "math", "safety"}
    if (not isinstance(counts, dict) or set(counts) != required
            or any(type(v) is not int or v < 0 for v in counts.values())
            or sum(counts.values()) != len(training)
            or counts["math"] * 100 > 15 * len(training)
            or manifest.get("training_sha256") != sha(training)
            or manifest.get("source_sha256") != source_sha256
            or any(counts[k] <= 0 for k in ("prose", "code", "instruction", "safety"))):
        raise ValueError("missing or invalid five-domain selected raw-byte accounting / math cap")
    return {"manifest_sha256": sha(Path(path).read_bytes()), "domain_bytes": counts,
            "math_share": counts["math"] / len(training),
            "accounting": "caller_supplied_not_independently_verified"}


def fit_head(model, data, seconds, seed=93):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("positive finite training duration required")
    head = freeze_for_head(model)
    head.calibrated.fill_(False)
    start = time.monotonic()
    # Reserve half the requested time for head updates, rather than letting
    # frozen-model feature extraction consume the entire budget.
    x, final, rms, y = collect(model, data, start + seconds / 2)
    error = (final.argmax(-1) != y).float()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    steps = 0
    while steps == 0 or time.monotonic() < start + seconds:
        ix = torch.randint(y.numel(), (min(256, y.numel()),), generator=rng).to(y.device)
        stem = head(x[ix])
        score = head.error_logits(stem, final[ix], rms[ix])
        loss = F.cross_entropy(stem, y[ix]) + F.binary_cross_entropy_with_logits(score, error[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        steps += 1
        if y.device.type == "cuda":
            torch.cuda.synchronize(y.device)
    if any(p.grad is not None for name, p in model.named_parameters()
           if not name.startswith("stem_head.")):
        raise RuntimeError("base gradient isolation failed")
    return {"examples": y.numel(), "optimizer_steps": steps, "elapsed_seconds": time.monotonic() - start}


@torch.no_grad()
def scores(model, data):
    head = model.stem_head
    x, final, rms, y = collect(model, data)
    stem = head(x)
    f = head.features(stem, final, rms)
    error = (final.argmax(-1) != y).float()
    return head.error_logits(stem, final, rms).cpu(), f[:, 2].cpu(), error.cpu()


def calibration_metrics(p, y):
    p, y = p.double().cpu(), y.double().cpu()
    pos, neg = int(y.sum()), len(y) - int(y.sum())
    # Tie-aware Mann–Whitney rank statistic.
    auc = None
    if pos and neg:
        order = p.argsort(stable=True)
        sorted_p, sorted_y = p[order], y[order]
        _, counts = sorted_p.unique_consecutive(return_counts=True)
        previous_neg, wins, i = 0., 0., 0
        for count in counts.tolist():
            positives = float(sorted_y[i:i + count].sum())
            negatives = count - positives
            wins += positives * (previous_neg + negatives / 2)
            previous_neg += negatives
            i += count
        auc = wins / (pos * neg)
    ece = 0.
    bins = (p * 15).long().clamp(0, 14)
    for i in range(15):
        mask = bins == i
        if mask.any():
            ece += float(mask.double().mean() * (p[mask].mean() - y[mask].mean()).abs())
    return {"auroc": auc, "ece_15": ece, "brier": float((p - y).square().mean()),
            "examples": len(y), "errors": pos}


@torch.no_grad()
def anchor_bpb(model, data):
    cache = model.new_kv_cache(fast_kv_cache=True)
    terms = []
    for byte, label in zip(data, data[1:]):
        logits = cache.append(byte)
        terms.append(float(-logits.double().log_softmax(0)[label] / math.log(2.)))
    return math.fsum(terms) / len(terms)


def load_runtime(path, device, expected_sha=None):
    raw = read_snapshot(Path(path), NexusExpanseUnified.SNAPSHOT_LIMIT, expected_sha)
    runtime = NexusExpanseUnified.restore(raw, decode_device=device, fast_kv_cache=True)
    if runtime.snapshot_quant != "int8":
        raise ValueError("Phase 93/94 requires INT8 source")
    return raw, runtime


def train_and_export(runtime, training, calibration, seconds, method, output):
    model = runtime.stream.model
    before = base_digest(model)
    result = fit_head(model, training, seconds)
    # Quantize and restore before calibration so the scored brake uses the
    # same weights as the portable INT8 export.
    cpu_head = attach_head(runtime.backbone)
    cpu_head.load_state_dict(model.stem_head.state_dict())
    provisional = runtime.snapshot(snapshot_quant="int8")
    quantized = NexusExpanseUnified.restore(provisional, decode_device=model.emb.weight.device,
                                              fast_kv_cache=True)
    if base_digest(quantized.stream.model) != before or base_digest(model) != before:
        raise RuntimeError("frozen base state changed")
    score, entropy, labels = scores(quantized.stream.model, calibration)
    fit_calibration(quantized.stream.model.stem_head, score, labels, method)
    quantized.backbone.stem_head.load_state_dict(quantized.stream.model.stem_head.state_dict())
    entropy_head = StemHead(1)
    fit_calibration(entropy_head, entropy, labels, method)
    payload = quantized.snapshot(snapshot_quant="int8")
    if Path(output).exists():
        raise ValueError("refusing to overwrite snapshot")
    with Path(output).open("xb") as handle:
        handle.write(payload)
    restored = NexusExpanseUnified.restore(payload, decode_device=model.emb.weight.device,
                                            fast_kv_cache=True)
    if base_digest(restored.stream.model) != before:
        raise RuntimeError("export changed base state")
    result.update(base_state_exact=True, snapshot_sha256=sha(payload),
                  int8_repack_exact=restored.snapshot(snapshot_quant="int8") == payload)
    return restored, entropy_head, result


def generate_stem_command(args, prompt):
    if (not args.stem_draft_head or args.specialist_bank is not None or args.adapt
            or not args.no_episodic or args.engram_index is not None
            or args.self_monitor or args.repetition_penalty != 1.0 or args.route_domain is not None
            or args.route_mode is not None or args.monitor is not None
            or args.monitor_sha256 is not None or args.engram_index_sha256 is not None):
        raise ValueError("stem decode requires --stem-draft-head --no-episodic and a plain snapshot; no mixed/adaptive filters")
    from benchmarks import gate17_gpu_scaling_harness as scaling
    device = scaling.device_for(args.device, "fp32")
    with forbid_donor_forward() as guard:
        raw, runtime = load_runtime(args.snapshot, device, args.snapshot_sha256)
        if runtime.reader.events or runtime.reader.pending is not None:
            raise ValueError("stem decode requires a fresh snapshot cursor")
        output, details = decode(runtime.stream, prompt, args.max_bytes, k=args.speculative_draft_k,
                                 temperature=args.temperature, top_p=args.top_p, seed=args.seed,
                                 parallel=args.stem_parallel_verify, brake=args.epistemic_brake,
                                 threshold=args.brake_threshold)
        print(json.dumps(dict(command="generate", generated_hex=output.hex(),
                              generated_text=output.decode("utf-8", errors="replace"),
                              generated_bytes=len(output), snapshot_sha256=sha(raw),
                              donor_forward_calls=guard.donor_forward_calls, **details)))


def train_stem_command(args):
    if (not args.stem_draft_head or not args.train_stem_head_only or not args.init_snapshot
            or not args.train_file or not args.stem_calibration_file or not args.stem_corpus_manifest or not args.save_snapshot
            or args.snapshot_quant != "int8" or args.dtype != "fp32"):
        raise ValueError("head-only train requires both flags, --init-snapshot, --train-file, "
                         "--stem-calibration-file, --save-snapshot and --snapshot-quant int8 (FP32 compute)")
    from benchmarks import gate17_gpu_scaling_harness as scaling
    device = scaling.device_for(args.device, "fp32")
    splits = read_splits([args.train_file, args.stem_calibration_file])
    check_training_manifest(args.stem_corpus_manifest, splits[0][0], splits[0][1]["source_sha256"])
    with forbid_donor_forward() as guard:
        _, runtime = load_runtime(args.init_snapshot, device)
        _, _, result = train_and_export(runtime, splits[0][0], splits[1][0], args.stem_seconds,
                                       args.stem_calibration, args.save_snapshot)
        print(json.dumps(dict(command="train", donor_forward_calls=guard.donor_forward_calls, **result)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("snapshot", "train-file", "calibration-file", "eval-file", "fw128",
                 "out", "export"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--snapshot-sha256", required=True)
    p.add_argument("--corpus-manifest", required=True, type=Path)
    p.add_argument("--excluded-pack", required=True, type=Path, action="append",
                   help="repeat for each excluded benchmark byte stream")
    p.add_argument("--seconds", type=float, default=300.)
    p.add_argument("--max-split-bytes", type=int, default=8192)
    p.add_argument("--draft-k", type=int, choices=(4, 5, 6), default=4)
    p.add_argument("--decode-bytes", type=int, default=128)
    p.add_argument("--calibration", choices=("platt", "isotonic", "temperature"), default="platt")
    p.add_argument("--parallel", action="store_true", help="measure experimental parallel upper path")
    args = p.parse_args(argv)
    if not torch.cuda.is_available() or args.max_split_bytes < 32 or args.decode_bytes < 1:
        raise ValueError("CUDA and valid qualification sizes required")
    torch.manual_seed(93)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.out.exists() or args.export.exists():
        raise ValueError("choose new external output paths")
    if Path(args.out).resolve() == Path(args.export).resolve():
        raise ValueError("receipt and snapshot must differ")
    device = torch.device("cuda")
    with forbid_donor_forward() as guard:
        raw, runtime = load_runtime(args.snapshot, device, args.snapshot_sha256)
        model = runtime.stream.model
        if (len(model.layers), model.boundary_upper_start, model.lower_dim, model.lower_heads) != (16, 4, 768, 12):
            raise ValueError("not the specified Phase 71 geometry")
        if getattr(model, "stem_head", None) is not None:
            raise ValueError("qualification requires a frozen headless base")
        base_params = sum(p.numel() for p in model.parameters())
        splits = read_splits([args.train_file, args.calibration_file, args.eval_file, args.fw128],
                             args.max_split_bytes)
        (train, cal, held, anchor) = [row[0] for row in splits]
        selected_windows = {s[i:i+32] for s in (train, cal, held, anchor) for i in range(len(s)-31)}
        exclusions = []
        for path in args.excluded_pack:
            content = path.read_bytes()
            if any(content[i:i+32] in selected_windows for i in range(len(content)-31)):
                raise ValueError("selected stream overlaps excluded benchmark pack")
            exclusions.append({"sha256": sha(content), "bytes": len(content)})
        accounting = check_training_manifest(args.corpus_manifest, train, splits[0][1]["source_sha256"])
        before = anchor_bpb(model, anchor)
        trained, entropy_head, fit = train_and_export(runtime, train, cal, args.seconds,
                                                      args.calibration, args.export)
        model = trained.stream.model
        after = anchor_bpb(model, anchor)
        error, entropy, labels = scores(model, held)
        brake = calibration_metrics(model.stem_head.error_probability(error.to(device)).cpu(), labels)
        control = calibration_metrics(entropy_head.error_probability(entropy), labels)
        prompt = held[:32]
        # Native cache baseline, no auxiliary memory filters.
        def native():
            cache = model.new_kv_cache(fast_kv_cache=True)
            logits = cache.rebuild(prompt)
            out = bytearray()
            for _ in range(args.decode_bytes):
                byte = int(logits.argmax())
                out.append(byte)
                logits = cache.append(byte)
            return bytes(out), cache.tensor_bytes
        def candidate():
            cache = model.new_kv_cache(fast_kv_cache=True)
            output, stats = decode(cache, prompt, args.decode_bytes, k=args.draft_k,
                                   parallel=args.parallel)
            return output, cache.tensor_bytes, stats
        def timed(fn):
            torch.cuda.synchronize()
            start = time.perf_counter()
            value = fn()
            torch.cuda.synchronize()
            return value, time.perf_counter() - start
        native()
        candidate()
        (baseline, base_kv), elapsed_base = timed(native)
        (output, kv, stats), elapsed = timed(candidate)
        count = sum(p.numel() for p in model.stem_head.parameters())
        receipt = dict(schema="nexus-phase93-94-local-gpu-candidate-v1",
                       source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                       source_snapshot_sha256=sha(raw), device=torch.cuda.get_device_name(),
                       torch_version=str(torch.__version__), split_manifests=[row[1] for row in splits],
                       fit=fit, accounting=accounting, exclusions=exclusions, params=count, param_overhead_pct=100 * count / base_params,
                       fw128_selected_bpb_before=before, fw128_selected_bpb_after=after,
                       fw128_selected_bpb_drift=after-before, exact_greedy=output == baseline,
                       resident_kv_delta=kv-base_kv, speedup=elapsed_base/elapsed,
                       speedup_target_met=output == baseline and elapsed_base/elapsed >= 1.5,
                       parallel_experimental=args.parallel, draft=stats, brake=brake,
                       calibrated_entropy=control, donor_forward_calls=guard.donor_forward_calls,
                       ENGINEERING="LOCAL_SINGLE_RUN_ONLY", SCIENTIFIC_GATE="UNQUALIFIED",
                       DEPLOYMENT="NOT_APPROVED",
                       limitations=["single seed, selected prefixes, no full corpus or five-pillar gate",
                                    "no claim of exact parallel floating-point distribution",
                                    "resident KV excludes transient rollback workspace"])
        with args.out.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print(json.dumps(receipt, allow_nan=False))
    return 0
