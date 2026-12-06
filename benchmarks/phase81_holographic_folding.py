"""Frozen five-seed CPU falsification gate for shared folded FFNs."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
from time import perf_counter

import torch
from torch.nn import functional as F

from benchmarks.gate17_gpu_scaling_harness import shuffled_index
from benchmarks.phase65_corpus import DOMAINS, WEIGHTS, build
from benchmarks.prefix_causality_dev import run_snapshot_probes
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.holographic import DEFAULT_BIAS_GAMMA, ROUTER_LOGIT_CAP, block_fwht, finish_holographic_step
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified

SEEDS = tuple(range(9301, 9306))
STEPS = 96
CONTEXT = 48
EVAL_WINDOWS = 40
CONFIG = dict(n_layers=6, dim=64, n_heads=4, ffn_mult=2, ffn_kind="dense", dropout=0.0,
              enable_skip=False, max_seq_len=CONTEXT, use_sdpa=True, fixed_eval_geometry=True,
              boundary_upper_start=4, lower_dim=48, lower_heads=4)
FOLDING = dict(holographic_modes=4, holographic_top_k=1, holographic_bias_gamma=DEFAULT_BIAS_GAMMA)
PROTECTED = ("prose", "code", "instruction")


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def training_batches(corpus, seed):
    for step in range(STEPS):
        rows = []
        for domain_index, domain in enumerate(DOMAINS):
            raw = corpus[domain]
            blocks = (len(raw) - 1) // CONTEXT
            count = WEIGHTS[domain] // 5
            for index in range(step * count, (step + 1) * count):
                start = CONTEXT * shuffled_index(index, blocks, seed + domain_index)
                rows.append(list(raw[start:start + CONTEXT + 1]))
        yield torch.tensor(rows)


def evaluation_batches(corpus):
    return {
        domain: torch.tensor([list(corpus[domain][i * CONTEXT:(i + 1) * CONTEXT + 1])
                              for i in range(WEIGHTS[domain] * EVAL_WINDOWS // 100)])
        for domain in DOMAINS
    }


def train(model, batches):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    elapsed = []
    for batch in batches:
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_neural(batch[:, :-1])[0]
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        loss.backward()
        optimizer.step()
        finish_holographic_step(model)
        elapsed.append(perf_counter() - start)
    return statistics.mean(elapsed) * 1000


@torch.inference_mode()
def score(model, batches):
    model.eval()
    histogram = {}

    def hook(counts, layer):
        def record(_module, _inputs, logits):
            _, chosen = layer.select_modes(logits)
            counts.add_(chosen.flatten().bincount(minlength=layer.modes))
        return record

    bpb = {}
    with ExitStack() as stack:
        if model.holographic_modes:
            for index in range(model.holographic_start, len(model.layers)):
                layer = model.layers[index].ffn
                histogram[index] = torch.zeros(layer.modes, dtype=torch.long)
                stack.callback(layer.router.register_forward_hook(hook(histogram[index], layer)).remove)
        for domain, batch in batches.items():
            logits = model.forward_neural(batch[:, :-1])[0]
            bpb[domain] = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten()).item() / math.log(2)
    bpb["aggregate"] = sum(bpb[d] * WEIGHTS[d] / 100 for d in DOMAINS)
    modes = {str(i): dict(assignments=c.tolist(), fractions=(c.double() / c.sum()).tolist(),
                          router_bias=model.layers[i].ffn.router_bias.tolist()) for i, c in histogram.items()}
    return bpb, modes


@torch.inference_mode()
def replay(model, target):
    runtime = NexusExpanseUnified(model, CompactBigram.restore(b"BG01"))
    fp32 = runtime.snapshot()
    raw, report = snapshot_checks(runtime, snapshot_quant="int8")
    target.write_bytes(raw)
    ordinary = NexusExpanseUnified.restore(raw)
    fast = NexusExpanseUnified.restore(raw, fast_decode=True, fast_kv_cache=True)
    raw_bytes = bytes(range(CONTEXT + 17)) + b"\xff\x00\xf0\x9f\x91\x8b"
    max_diff = max((ordinary.step(byte, adapt=False).mixed - fast.step(byte, adapt=False).mixed)
                   .abs().max().item() for byte in raw_bytes)
    kv_bytes = ordinary.stream.tensor_bytes
    warm = ordinary.snapshot(snapshot_quant="int8")
    exact_repack = NexusExpanseUnified.restore(warm).snapshot(snapshot_quant="int8") == warm
    assert warm == fast.snapshot(snapshot_quant="int8")
    return {**report, "kv_bytes": kv_bytes, "fp32_sha256": sha(fp32), "int8_sha256": sha(raw),
            "int8_bytes": len(raw), "fast_ordinary_max_diff": max_diff, "rolling_exact_repack": exact_repack}, fp32


def orthogonality():
    rng = torch.Generator().manual_seed(81)
    checks = {}
    for width in (64, 768, 1024):
        x = torch.randn((8, width), generator=rng)
        matrix = block_fwht(torch.eye(width))
        inverse_error = (block_fwht(block_fwht(x)) - x).abs().max().item()
        gram_error = (matrix @ matrix.T - torch.eye(width)).abs().max().item()
        checks[str(width)] = dict(block=width & -width, inverse_max_abs=inverse_error,
                                  gram_max_abs=gram_error, passed=max(inverse_error, gram_error) <= 1e-5)
    return checks


def run_seed(seed, fit, check, output):
    torch.manual_seed(seed)
    control = NexusExpanseByteCore(**CONFIG)
    torch.manual_seed(seed)
    folded = NexusExpanseByteCore(**CONFIG, **FOLDING, holographic_seed=seed)
    folded_state = folded.state_dict()
    assert all(torch.equal(tensor, folded_state[name]) for name, tensor in control.state_dict().items())
    batches = list(training_batches(fit, seed))
    arms = (("dense", control), ("folded", folded))
    if seed % 2 == 0:
        arms = arms[::-1]
    elapsed = {name: train(model, batches) for name, model in arms}
    dense_bpb, _ = score(control, check)
    folded_bpb, loads = score(folded, check)
    baseline, dense_fp32 = replay(control, output / f"seed-{seed}-dense.int8")
    (output / f"seed-{seed}-dense.fp32").write_bytes(dense_fp32)
    treatment, _ = replay(folded, output / f"seed-{seed}.int8")
    change = {d: folded_bpb[d] - dense_bpb[d] for d in (*DOMAINS, "aggregate")}
    params_a = sum(p.numel() for p in control.parameters())
    params_b = sum(p.numel() for p in folded.parameters())
    expected_parameters = 3 * CONFIG["dim"] * FOLDING["holographic_modes"] * (
        CONFIG["n_layers"] - CONFIG["boundary_upper_start"])
    assert params_b - params_a == expected_parameters
    width = CONFIG["dim"]
    layer_count = CONFIG["n_layers"] - CONFIG["boundary_upper_start"]
    upper_macs = 2 * width * (width * CONFIG["ffn_mult"]) * layer_count
    router_macs = width * FOLDING["holographic_modes"] * layer_count
    added_kv = treatment["kv_bytes"] - baseline["kv_bytes"]
    return dict(seed=seed, dense_bpb=dense_bpb, folded_bpb=folded_bpb, folded_minus_dense_bpb=change,
                mode_load=loads, dense_parameters=params_a, folded_parameters=params_b,
                parameter_overhead=(params_b - params_a) / params_a, added_kv_bytes=added_kv,
                dense_upper_ffn_macs_per_boundary=upper_macs, folded_upper_ffn_macs_per_boundary=upper_macs,
                upper_router_macs_per_boundary=router_macs,
                upper_fwht_adds_per_boundary=2 * width * int(math.log2(width & -width)) * layer_count,
                upper_fwht_scale_and_key_multiplies_per_boundary=4 * width * layer_count,
                dense_replay=baseline, folded_replay=treatment,
                cpu_mean_step_ms=elapsed, cpu_folded_to_dense_step_ratio=elapsed["folded"] / elapsed["dense"],
                execution_order=[name for name, _ in arms],
                quality_pass=change["aggregate"] < 0 and all(change[d] <= .01 for d in PROTECTED),
                strict_protected_quality_pass=change["aggregate"] < 0 and all(change[d] <= 0 for d in PROTECTED),
                load_pass=all(.125 <= f <= .375 for row in loads.values() for f in row["fractions"]),
                footprint_pass=(params_b - params_a) / params_a <= .03 and added_kv == 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if git("status", "--porcelain"):
        raise ValueError("run from the clean preregistered source commit")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit, check, manifest = build()
    frozen = Path(__file__).resolve().parents[1] / "docs" / "PHASE81_CORPUS_MANIFEST.json"
    if manifest != json.loads(frozen.read_text()):
        raise ValueError("corpus differs from the preregistration")
    check = evaluation_batches(check)
    with forbid_donor_forward() as guard:
        rows = []
        for seed in SEEDS:
            record = run_seed(seed, fit, check, args.out)
            (args.out / f"seed-{seed}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
            rows.append(record)
        probes = run_snapshot_probes(args.out, SEEDS)
    quality, strict, loads, footprint = (sum(r[key] for r in rows) for key in
                                          ("quality_pass", "strict_protected_quality_pass",
                                           "load_pass", "footprint_pass"))
    result = dict(source_sha=git("rev-parse", "HEAD"), source_tree=git("rev-parse", "HEAD^{tree}"),
                  base_sha="2f2557f349b0af1aa2c2d57cbcbd0c5e85bac4a8", protocol="phase81-synthetic-cpu-v1",
                  router_logit_cap=ROUTER_LOGIT_CAP,
                  torch=str(torch.__version__), python=platform.python_version(), machine=platform.machine(),
                  corpus=manifest, seeds=SEEDS, geometry=CONFIG, folding=FOLDING, steps_per_arm=STEPS,
                  training_math_target_fraction=.15, held_out_target_bytes={d: t[:, 1:].numel() for d, t in check.items()},
                  fwht=orthogonality(), prefix_probes=probes, donor_forward_calls=guard.donor_forward_calls,
                  per_seed=rows, aggregate=dict(quality_wins=quality, strict_quality_wins=strict,
                      load_passes=loads, footprint_passes=footprint,
                      mean_folded_minus_dense_bpb=statistics.mean(r["folded_minus_dense_bpb"]["aggregate"]
                                                                 for r in rows),
                      mean_folded_to_dense_cpu_step_ratio=statistics.mean(r["cpu_folded_to_dense_step_ratio"]
                                                                          for r in rows)),
                  scientific_gate="PASS" if quality >= 4 and loads == footprint == 5 else "FAIL",
                  repository_protected_gate="PASS" if strict >= 4 else "FAIL", deployment="UNVERIFIED")
    (args.out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
