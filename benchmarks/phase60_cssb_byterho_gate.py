"""Frozen Phase 60 A/B/C engineering and RTX qualification driver."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from benchmarks import gate17_gpu_scaling_harness as native
from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase57_harbor_bridge import parity
from benchmarks.prefix_causality_dev import run as prefix_check
from benchmarks.stem_training import StemCache, stem_forward, upper_logits
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import read_snapshot
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch

BASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
SEEDS = range(7201, 7206)
ARMS = {"A": (), "B": ("--cache-stem-layers",), "C": ("--cache-stem-layers",)}


def cli(args, root=ROOT):
    env = dict(os.environ, PYTHONHASHSEED="0", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    proc = subprocess.run([sys.executable, "-m", "nexus_expanse.cli", *map(str, args)], cwd=root,
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    return proc.stdout


def native_checkpoint(directory, epoch, device):
    record = json.loads((directory / f"gate17-epoch-{epoch:02d}.json").read_bytes())
    identity = record["identity"]
    weights = torch.load(directory / f"gate17-epoch-{epoch:02d}.pt", weights_only=True, map_location="cpu")
    model = native.model_for(native.Geometry(**identity["geometry"]), identity["backbone"], device,
                             use_sdpa=identity.get("use_sdpa", False),
                             snapshot_architecture=identity["snapshot_architecture"])
    model.load_state_dict(dict(weights["model"], **weights["ema"]["shadow"]))
    return model.eval()


@torch.inference_mode()
def held_bpb(model, held, device, blocks, batch_size):
    context = model.max_seq_len
    blocks = min(blocks, native.block_count(held, context))
    nll = count = 0
    for start in range(0, blocks, batch_size):
        batch, keep, valid = native.make_batch(
            [(held, j) for j in range(start, min(blocks, start + batch_size))], context, device)
        nll += float(native.loss_for(model, batch, keep, "bf16", device, reduction="sum"))
        count += valid
    return nll / (count * math.log(2))


def inference(raw, seed):
    restored = NexusExpanseUnified.restore(raw)
    exact = restored.snapshot(snapshot_quant="int8") == raw
    engine = VerifiedByteSearch(raw, always_wake=True, no_episodic=True, fast_kv_cache=True)
    worst = 0.
    for probe in range(100):
        prefix = random.Random(seed * 100 + probe).randbytes(4)
        a = engine.forecast_trace(b"p", prefix + b"A")[:-1]
        b = engine.forecast_trace(b"p", prefix + b"B")[:-1]
        worst = max(worst, float((a - b).abs().max()))
    return exact, worst


def run_arm(work, paths, config, seed, arm, device, *, release=ROOT):
    work.mkdir()
    target = work / "snapshot.pt"
    epochs, steps, batch, blocks, cut = (config[key] for key in ("epochs", "steps", "batch", "eval_blocks", "cut"))
    options = ["train", "--directory", work, "--device", device.type, "--dtype", "bf16", "--use-sdpa",
               "--train-file", paths["fit"], "--eval-file", paths["held"], "--init-snapshot", paths["base"],
               "--seed", seed, "--epochs", epochs, "--steps-per-epoch", steps, "--batch-per-domain", batch,
               "--eval-blocks", blocks, "--optimizer", "adamw", "--lr-schedule", "wsd", "--ema-decay", ".98"]
    if arm != "A":
        options += [*ARMS[arm], cut]
    if arm == "C":
        options += ["--byte-rho-topk", ".30", "--byte-rho-anchor", ".05"]
    elapsed, curve = 0., []
    for epoch in range(1, epochs + 1):
        export = ["--save-snapshot", target, "--snapshot-quant", "int8"] if epoch == epochs else []
        started = time.perf_counter()
        stdout = cli(options + export, root=release)
        elapsed += time.perf_counter() - started
        if device.type == "cuda":
            model = native_checkpoint(work, epoch, device)
            score = held_bpb(model, paths["held"].read_bytes(), device, blocks, batch)
            del model
            torch.cuda.empty_cache()
            curve.append(dict(epoch=epoch, total_seconds=elapsed, held_bpb=score))
    exported = json.loads(stdout.splitlines()[-1])
    record = json.loads((work / "gate17.json").read_bytes())
    exact, prefix = inference(target.read_bytes(), seed)
    base = NexusExpanseUnified.restore(paths["base"].read_bytes()).backbone
    stitched = NexusExpanseUnified.restore(target.read_bytes()).backbone
    stem_drift = 0.
    if arm != "A":
        original = base.state_dict()
        stem_drift = max(float((value - original[name]).abs().nan_to_num().max())
                         for name, value in stitched.state_dict().items()
                         if name.startswith(("emb.", "pos_emb.")) or
                         name.startswith("layers.") and int(name.split(".")[1]) < cut)
    result = dict(arm=arm, elapsed=elapsed, curve=curve, exact_int8=exact, prefix_max_diff=prefix,
                  frozen_stem_max_diff=stem_drift, donor_forward_calls=exported["donor_forward_calls"],
                  delta_params=sum(p.numel() for p in stitched.parameters()) - sum(p.numel() for p in base.parameters()),
                  epoch_checkpoint_sha256=[row["sha256"] for row in record["epochs"]],
                  final_checkpoint_sha256=record["checkpoint_sha256"], snapshot_sha256=digest(target),
                  peak_cache_bytes=max((row["telemetry"].get("stem_cache_peak_bytes", 0) for row in record["epochs"]), default=0))
    return result, target


def live_scores(paths, work, arms, config, seed):
    a, b, c = (arms[key][0] for key in ("A", "B", "C"))
    budget = a["elapsed"]
    target = a["curve"][-1]["held_bpb"]
    reached = next((point for point in c["curve"] if point["held_bpb"] <= target), None)
    equal_time = [point for point in c["curve"] if point["total_seconds"] <= budget]
    selected = equal_time[-1] if equal_time else None
    quality = dict(speed_ratio=None if reached is None else reached["total_seconds"] / budget,
                   equal_wall_held_win=bool(selected and selected["held_bpb"] < target))
    if selected is None:
        return dict(**quality, anchor_delta=None, ladder_delta=None, passed=False)
    model = native_checkpoint(work / "C", selected["epoch"], torch.device("cpu"))
    snapshot = work / "C-equal-wall.pt"
    snapshot.write_bytes(native.build_unified(model, {"stream": paths["fit"].read_bytes()}).snapshot(snapshot_quant="int8"))

    def score(path, mode):
        flags = ["--pack-jsonl", paths["fw128"]] if mode == "eval-perplexity" else [
            "--tasks-jsonl", paths["ladder"], "--candidates", 1]
        return json.loads(cli([mode, "--snapshot", path, "--device", "cuda", "--always-wake",
                               "--no-episodic", *flags]))["overall"]

    anchor = score(snapshot, "eval-perplexity")["bpb"] - score(paths["base"], "eval-perplexity")["bpb"]
    recovered = score(snapshot, "eval-ladder")
    baseline = score(arms["A"][1], "eval-ladder")
    ladder = recovered["passed"] / recovered["total"] - baseline["passed"] / baseline["total"]
    return dict(**quality, anchor_delta=anchor, ladder_delta=ladder,
                passed=quality["speed_ratio"] is not None and quality["speed_ratio"] <= .45
                and quality["equal_wall_held_win"] and anchor <= .01 and ladder >= 0)


def cache_precision(work, source, data):
    rt = NexusExpanseUnified.restore(source.read_bytes())
    model = rt.backbone.train()
    model.use_sdpa = True
    for layer in model.layers:
        layer.use_sdpa = True
        layer.ffn.enable_skip = False
    rows = [(data, 0), (data, 1)]
    from functools import partial
    make_batch = partial(native.make_batch, context=model.max_seq_len, device=torch.device("cpu"))
    batch, _, _ = make_batch(rows)
    result = {}
    with torch.no_grad():
        full = model.forward_neural(batch[:, :-1])[0]
        h, mask = stem_forward(model, batch[:, :-1], 2)
        for quant in ("int8", "bf16"):
            cache = StemCache(work / quant, {"stream": data}, ("stream",), native.block_count,
                              context=model.max_seq_len, width=model.dim, reference=False, quant=quant)
            cache.prepare(model, 2, make_batch, torch.device("cpu"), "fp32", 2, {})
            saved, _ = cache.read(rows, torch.device("cpu"))
            decoded = upper_logits(model, saved, mask, 2)
            diff = float((decoded - full).abs().max())
            limit = .01 if quant == "int8" else .00001
            result[quant] = dict(unrounded_logit_max_diff=diff, required_max_diff=limit, passed=diff <= limit,
                                 bf16_boundary_exact=(torch.equal(decoded, upper_logits(model, h.bfloat16(), mask, 2))
                                                      if quant == "bf16" else None))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory outside checkout")
    parser.add_argument("--release", type=Path, help="clean v3.15.0 checkout for CPU parity")
    parser.add_argument("--manifest", type=Path, help="SHA-bound live input specification")
    args = parser.parse_args()
    root = args.out.resolve()
    if root.is_relative_to(ROOT) or root.exists() or git(ROOT, "status", "--porcelain"):
        parser.error("use a new external output directory and a clean committed source")
    device = native.device_for(args.device, "bf16")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    head = git(ROOT, "rev-parse", "HEAD")
    report = dict(schema="nexus-phase60-cssb-byterho-gate-v1", device=device.type, source_commit=head,
                  source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"), release_commit=BASE,
                  protocol_sha256=digest(ROOT / "docs/PHASE60_CSSB_BYTERHO_PREREG.md"))
    root.mkdir(parents=True)
    if device.type == "cpu":
        if args.release is None or git(args.release, "rev-parse", "HEAD") != BASE or git(args.release, "status", "--porcelain"):
            parser.error("CPU mode needs a clean v3.15.0 --release checkout")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = NexusExpanseByteCore(dim=32, n_heads=4, n_layers=3, ffn_mult=2, max_seq_len=16,
                                         dropout=0, enable_skip=False, ffn_kind="dense", untied_readout=True)
        paths = {key: root / key for key in ("base", "fit", "held")}
        counts = CompactBigram.from_dense(np.zeros((256, 256), dtype="<u4"))
        paths["base"].write_bytes(NexusExpanseUnified(model, counts).snapshot(snapshot_quant="int8"))
        paths["fit"].write_bytes(bytes(range(128)) * 4)
        paths["held"].write_bytes(bytes(range(128, 256)) * 2)
        cases = {"offline": (paths, dict(epochs=1, steps=2, batch=2, eval_blocks=2, cut=2))}
        report["codec_precision"] = cache_precision(root, paths["base"], paths["fit"].read_bytes())
        report["controlled_flag_off"] = parity(root, args.release, paths["base"])
    else:
        prop = torch.cuda.get_device_properties(device)
        if "RTX 5070 Ti" not in prop.name or not 11 <= prop.total_memory / 2**30 < 13 or args.manifest is None:
            parser.error("CUDA gate requires the 12 GiB RTX 5070 Ti and --manifest")
        manifest = json.loads(args.manifest.read_bytes())
        if set(manifest) != {"specialist", "generalist"}:
            parser.error("manifest must specify specialist and generalist runs")
        report.update(gpu=prop.name, gpu_bytes=prop.total_memory, manifest_sha256=digest(args.manifest))
        cases = {}
        for label, case in manifest.items():
            paths = {}
            for key in ("base", "fit", "held", "fw128", "ladder"):
                entry = case[key]
                paths[key] = (args.manifest.parent / entry["path"]).resolve()
                if digest(paths[key]) != entry["sha256"]:
                    raise ValueError(f"{label}/{key} checksum mismatch")
            rt = NexusExpanseUnified.restore(read_snapshot(paths["base"], NexusExpanseUnified.SNAPSHOT_LIMIT))
            model = rt.backbone
            if (not isinstance(model, NexusExpanseByteCore) or model.dim != 1024 or len(model.layers) != 16
                    or rt.max_seq_len != 512 or model.readout is None or rt.snapshot_quant != "int8"):
                raise ValueError("expected a native 1024x16 context-512 untied INT8 source")
            del model, rt
            config = {key: case[key] for key in ("epochs", "steps", "batch", "eval_blocks")}
            if any(type(value) is not int or value < 1 for value in config.values()):
                raise ValueError("training budgets must be positive integers")
            cases[label] = paths, dict(config, cut=9)

    report["standalone_prefix"] = prefix_check()
    report["cases"] = {}
    all_pass = True
    for label, (paths, config) in cases.items():
        rows = []
        for seed in SEEDS:
            work = root / f"{label}-{seed}"
            work.mkdir()
            arms = {arm: run_arm(work / arm, paths, config, seed, arm, device) for arm in ARMS}
            invariants = all(row["exact_int8"] and row["prefix_max_diff"] == 0 and row["delta_params"] == 0
                             and row["frozen_stem_max_diff"] == 0 and row["donor_forward_calls"] == 0
                             and row["peak_cache_bytes"] <= 16_000_000_000 for row, _ in arms.values())
            result = dict(seed=seed, arms=[item[0] for item in arms.values()], invariants=invariants)
            if device.type == "cuda":
                result["science"] = live_scores(paths, work, arms, config, seed)
            elif seed == 7201:
                baseline, _ = run_arm(work / "release", paths, config, seed, "A", device, release=args.release)
                compared = ("epoch_checkpoint_sha256", "final_checkpoint_sha256", "snapshot_sha256")
                result["release_training_parity"] = all(baseline[k] == arms["A"][0][k] for k in compared)
                invariants = invariants and result["release_training_parity"]
            all_pass &= invariants
            rows.append(result)
            print(label, seed, "invariants", invariants, flush=True)
        report["cases"][label] = rows
    all_pass &= report["standalone_prefix"]["max_diff"] == 0 and not report["standalone_prefix"]["fails"]
    if device.type == "cpu":
        all_pass &= all(report["controlled_flag_off"].values())
    tolerance_pass = device.type != "cpu" or all(row["passed"] for row in report["codec_precision"].values())
    report["engineering"] = "PASS" if all_pass and tolerance_pass else "FAIL"
    report["scientific"] = ("UNVERIFIED" if device.type == "cpu" else "PASS" if all_pass and
                            all(sum(row["science"]["passed"] for row in rows) >= 4
                                for rows in report["cases"].values()) else "FAIL")
    atomic(root / "receipt.json", report)


if __name__ == "__main__":
    main()
