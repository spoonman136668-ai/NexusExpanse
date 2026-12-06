"""Frozen Phase 82 matched-step CPU test of the boundary lookahead objective."""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
from time import perf_counter

import torch
from torch.nn import functional as F

from benchmarks.gate17_gpu_scaling_harness import git, loss_for, shuffled_index
from benchmarks.phase65_corpus import DOMAINS, WEIGHTS, build
from benchmarks.prefix_causality_dev import run_snapshot_probes
from nexus_expanse.boundary_jepa import inference_backbone, training_bundle
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.jepa import state_hash
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified

BASE = "6add32128306c4bfed0f84473e002e57605a5d7b"
SEEDS = (9401, 9402, 9403, 9404, 9405)
COEFF = 0.05
CONTEXT = 48
STEPS = 96
EVAL_WINDOWS = 40
CPU = torch.device("cpu")
PROTECTED = ("prose", "code", "instruction")
CONFIG = dict(n_layers=6, dim=64, n_heads=4, ffn_mult=2, ffn_kind="dense", dropout=0.0,
              enable_skip=False, max_seq_len=CONTEXT, use_sdpa=True, fixed_eval_geometry=True,
              boundary_upper_start=4, boundary_stride_cap=16)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def batches(corpus, seed):
    for step in range(STEPS):
        rows = []
        for i, domain in enumerate(DOMAINS):
            raw = corpus[domain]
            blocks = (len(raw) - 1) // CONTEXT
            count = WEIGHTS[domain] // 5
            for index in range(step * count, (step + 1) * count):
                start = CONTEXT * shuffled_index(index, blocks, seed + i)
                rows.append(list(raw[start:start + CONTEXT + 1]))
        yield torch.tensor(rows)


def evaluation_batches(corpus):
    return {domain: [list(raw[i * CONTEXT:(i + 1) * CONTEXT + 1])
                     for i in range(WEIGHTS[domain] * EVAL_WINDOWS // 100)]
            for domain, raw in corpus.items()}


def train(model, ordered_batches):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    times, nll, trace = [], [], []
    for batch, keep in ordered_batches:
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, batch, keep, "fp32", CPU, jepa_trace=trace)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training objective")
        loss.backward()
        optimizer.step()
        times.append(perf_counter() - start)
        nll.append(float(loss.detach()))
    auxiliary = [float(loss) for loss, _ in trace]
    if any(not math.isfinite(v) or not 0 <= v <= 2 + 1e-6 for v in auxiliary):
        raise ValueError("invalid boundary cosine distance")
    return dict(mean_cpu_step_ms=1000 * statistics.mean(times), joint_loss_mean=statistics.mean(nll),
                jepa_curve=auxiliary, jepa_pairs=[count for _, count in trace])


@torch.inference_mode()
def score(backbone, held):
    backbone.eval()
    results, boundary_features = {}, []
    for domain, windows in held.items():
        scores = []
        for window in windows:
            cache = backbone.new_kv_cache()
            row = []
            for index, byte in enumerate(window[:-1]):
                logits, _ = cache._observe(byte)
                row.append(logits)
                if cache.boundary_positions[-1] == index:
                    boundary_features.append(cache.upper_hidden[0])
            scores.append(torch.stack(row))
        targets = torch.tensor([window[1:] for window in windows])
        results[domain] = F.cross_entropy(torch.stack(scores).flatten(0, 1),
                                           targets.flatten()).item() / math.log(2)
    results["aggregate"] = sum(results[d] * WEIGHTS[d] / 100 for d in DOMAINS)
    features = torch.stack(boundary_features).double()
    normalized = F.layer_norm(features, (features.shape[-1],))
    centered = normalized - normalized.mean(0)
    covariance = centered.T @ centered / len(features)
    rms = covariance.diagonal().mean().sqrt().item()
    rank = (covariance.trace().square() / covariance.square().sum().clamp_min(1e-20)).item()
    return results, dict(boundaries=len(features), normalized_channel_rms=rms, effective_rank=rank)


@torch.inference_mode()
def export(backbone, path):
    runtime = NexusExpanseUnified(backbone, CompactBigram.restore(b"BG01"))
    fp32 = runtime.snapshot()
    raw, checks = snapshot_checks(runtime, snapshot_quant="int8")
    path.with_suffix(".fp32").write_bytes(fp32)
    path.with_suffix(".int8").write_bytes(raw)
    return raw, {**checks, "fp32_sha256": sha(fp32), "int8_sha256": sha(raw), "int8_bytes": len(raw)}


@torch.inference_mode()
def verify_decode(artifacts):
    measurements, native = {}, {}
    raw_bytes = bytes(range(CONTEXT + 17)) + b"\x00\xffutf-8"
    for arm, raw in artifacts.items():
        a = NexusExpanseUnified.restore(raw)
        b = NexusExpanseUnified.restore(raw, fast_decode=True, fast_kv_cache=True)
        diff = max((a.step(byte, adapt=False).mixed - b.step(byte, adapt=False).mixed).abs().max().item()
                   for byte in raw_bytes)
        warm = a.snapshot(snapshot_quant="int8")
        native[arm] = dict(kv_bytes=a.stream.tensor_bytes, ordinary_fast_max_diff=diff,
                           native_state_keys=list(a.backbone.state_dict()),
                           exact_repack=NexusExpanseUnified.restore(warm).snapshot(snapshot_quant="int8") == warm,
                           rolling_same_bytes=warm == b.snapshot(snapshot_quant="int8"))
        measurements[arm] = []

    for order in (("A", "B"), ("B", "A"), ("A", "B"), ("B", "A")):
        for arm in order:
            engine = NexusExpanseUnified.restore(artifacts[arm], fast_decode=True, fast_kv_cache=True)
            start = perf_counter()
            for byte in raw_bytes:
                engine.step(byte, adapt=False)
            measurements[arm].append(1e6 * (perf_counter() - start) / len(raw_bytes))

    return native, {arm: statistics.median(times) for arm, times in measurements.items()}


def run_seed(seed, fit, held, output):
    models = {}
    for arm, coeff in (("A", 0.0), ("B", COEFF)):
        torch.manual_seed(seed)
        models[arm] = training_bundle(NexusExpanseByteCore(**CONFIG), coeff)
    assert state_hash(models["A"]) == state_hash(inference_backbone(models["B"]))
    matched = [(batch, torch.ones_like(batch[:, 1:], dtype=torch.bool)) for batch in batches(fit, seed)]
    order = ("A", "B") if seed % 2 else ("B", "A")
    timing = {arm: train(models[arm], matched) for arm in order}
    arms, archives = {}, {}
    for arm, trained in models.items():
        backbone = inference_backbone(trained)
        bpb, dispersion = score(backbone, held)
        archives[arm], replay = export(backbone, output / f"seed-{seed}-{arm}.snapshot")
        arms[arm] = dict(bpb=bpb, representation=dispersion, replay=replay, training=timing[arm],
                         training_parameters=sum(p.numel() for p in trained.parameters()),
                         inference_parameters=sum(p.numel() for p in backbone.parameters()))
    replay, decode = verify_decode(archives)
    keys_equal = replay["A"]["native_state_keys"] == replay["B"]["native_state_keys"]
    for arm, checks in replay.items():
        assert not any("jepa" in k or "predictor" in k for k in checks.pop("native_state_keys"))
        arms[arm]["replay"].update(checks)
        arms[arm]["median_fast_decode_us_per_byte"] = decode[arm]
    delta = {d: arms["B"]["bpb"][d] - arms["A"]["bpb"][d] for d in (*DOMAINS, "aggregate")}
    target = arms["B"]["representation"]
    control = arms["A"]["representation"]
    stable = target["normalized_channel_rms"] >= max(.1, .5 * control["normalized_channel_rms"]) and (
        target["effective_rank"] >= max(2., .5 * control["effective_rank"]))
    param_delta = arms["B"]["inference_parameters"] - arms["A"]["inference_parameters"]
    kv_delta = replay["B"]["kv_bytes"] - replay["A"]["kv_bytes"]
    exact = all(r["ordinary_fast_max_diff"] == 0 and r["exact_repack"] and r["rolling_same_bytes"]
                for r in replay.values())
    curve = timing["B"]["jepa_curve"]
    paired = timing["B"]["jepa_pairs"]
    return dict(seed=seed, arms=arms, treatment_minus_control_bpb=delta, execution_order=order,
                inference_parameter_delta=param_delta, added_kv_bytes=kv_delta, native_state_keys_equal=keys_equal,
                cpu_train_step_ratio=timing["B"]["mean_cpu_step_ms"] / timing["A"]["mean_cpu_step_ms"],
                cpu_fast_decode_time_ratio=decode["B"] / decode["A"],
                jepa_curve_summary=dict(first_12_mean=statistics.mean(curve[:12]), last_12_mean=statistics.mean(curve[-12:]),
                                        minimum=min(curve), maximum=max(curve), mean_pairs=statistics.mean(paired),
                                        pair_share=sum(paired) / sum(mask.sum().item() for _, mask in matched)),
                aggregate_win=delta["aggregate"] < 0, protected_pass=all(delta[d] <= .01 for d in PROTECTED),
                matched_win=delta["aggregate"] < 0 and all(delta[d] <= .01 for d in PROTECTED),
                strict_win=delta["aggregate"] < 0 and all(delta[d] <= 0 for d in PROTECTED),
                no_representation_collapse=stable, inference_tax_pass=param_delta == kv_delta == 0 and exact and keys_equal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if git("status", "--porcelain"):
        raise ValueError("run from the clean preregistered commit")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit, held, manifest = build()
    frozen = Path(__file__).resolve().parents[1] / "docs" / "PHASE82_CORPUS_MANIFEST.json"
    if manifest != json.loads(frozen.read_text()):
        raise ValueError("corpus differs from the frozen Phase 82 manifest")
    held = evaluation_batches(held)
    with forbid_donor_forward() as guard:
        rows = []
        for seed in SEEDS:
            row = run_seed(seed, fit, held, args.out)
            (args.out / f"seed-{seed}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            rows.append(row)
        probes = run_snapshot_probes(args.out, SEEDS)
    counts = {key: sum(r[key] for r in rows) for key in (
        "aggregate_win", "protected_pass", "matched_win", "strict_win", "no_representation_collapse", "inference_tax_pass")}
    train_ratio = statistics.mean(r["cpu_train_step_ratio"] for r in rows)
    aggregate = dict(counts=counts, mean_bpb_deltas={d: statistics.mean(r["treatment_minus_control_bpb"][d]
                     for r in rows) for d in (*DOMAINS, "aggregate")}, mean_cpu_train_step_ratio=train_ratio,
                     cpu_train_overhead_target_met=train_ratio <= 1.15,
                     mean_cpu_fast_decode_ratio=statistics.mean(r["cpu_fast_decode_time_ratio"] for r in rows))
    gate = counts["matched_win"] >= 4 and counts["no_representation_collapse"] == counts["inference_tax_pass"] == 5
    evidence = dict(schema="nexus-expanse/phase82-boundary-jepa-dev/v1",
                    source_sha=git("rev-parse", "HEAD").decode().strip(), source_tree=git("rev-parse", "HEAD^{tree}").decode().strip(),
                    base_sha=BASE, boundary_runtime_source_sha="54c243dfbffe9a9f3efff72e38706d9640ffb7b0",
                    python=platform.python_version(), torch=str(torch.__version__),
                    geometry=CONFIG, seeds=SEEDS, coefficient=COEFF, steps_per_arm=STEPS, corpus=manifest,
                    math_target_byte_share=.15, held_out_target_bytes={d: len(rows) * CONTEXT for d, rows in held.items()},
                    donor_forward_calls=guard.donor_forward_calls, prefix_probes=probes, per_seed=rows, aggregate=aggregate,
                    scientific_gate="PASS" if gate else "FAIL",
                    repository_protected_gate="PASS" if gate and counts["strict_win"] >= 4 else "FAIL",
                    deployment="UNVERIFIED")
    (args.out / "results.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
