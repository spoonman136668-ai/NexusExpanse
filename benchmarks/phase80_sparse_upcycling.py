"""Frozen offline CPU comparison for full-width sparse upcycling."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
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
from nexus_expanse.jepa import state_hash
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.upcycling import footprint, router_warmup, upcycle_dense_to_moe

SEEDS = tuple(range(9201, 9206))
CONTEXT = 48
STEPS = 64
WARMUP = 4
EVAL_CONTEXTS = 20
PROTECTED = ("prose", "code", "instruction")
CONFIG = dict(n_layers=6, dim=64, n_heads=4, ffn_mult=2, ffn_kind="dense", dropout=0.0,
              enable_skip=False, max_seq_len=CONTEXT, use_sdpa=True, fixed_eval_geometry=True,
              boundary_upper_start=4, lower_dim=48, lower_heads=4)
OPTIONS = dict(n_experts=4, top_k=2, balance_coeff=0.01)
JITTER = dict(noise_std=0.0001, router_noise_std=0.01)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def train_batches(corpus, seed, offset):
    for step in range(STEPS):
        rows = []
        for domain_index, domain in enumerate(DOMAINS):
            raw = corpus[domain]
            count = (len(raw) - 1) // CONTEXT
            per_domain = WEIGHTS[domain] // 5
            for index in range((offset + step) * per_domain, (offset + step + 1) * per_domain):
                start = CONTEXT * shuffled_index(index, count, seed + domain_index)
                rows.append(list(raw[start:start + CONTEXT + 1]))
        yield torch.tensor(rows)


def train(model, batches, lr, warmup=0):
    model.requires_grad_(True)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    elapsed = []
    for step, batch in enumerate(batches):
        if warmup and step in (0, warmup):
            router_warmup(model, step < warmup)
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        x, y = batch[:, :-1], batch[:, 1:]
        logits, _, balance, _ = model.forward_neural(x, y)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        if model.upper_moe_experts:
            loss = loss + balance
        loss.backward()
        optimizer.step()
        elapsed.append(perf_counter() - start)
    return elapsed


def check_batches(corpus):
    result = {}
    for domain in DOMAINS:
        raw = corpus[domain]
        rows = WEIGHTS[domain] * EVAL_CONTEXTS // 100
        result[domain] = torch.tensor([list(raw[i * CONTEXT:(i + 1) * CONTEXT + 1]) for i in range(rows)])
    return result


@torch.inference_mode()
def score(model, batches, *, loads=False):
    model.eval()
    histogram = {}

    def hook(counts, k):
        def record(_module, _inputs, logits):
            chosen = logits.float().argsort(dim=-1, descending=True, stable=True)[:, :k]
            counts.add_(chosen.flatten().bincount(minlength=len(counts)))
        return record

    results, logits_by_domain = {}, {}
    with ExitStack() as stack:
        if loads:
            for layer_index in range(model.upcycle_cut, len(model.layers)):
                ffn = model.layers[layer_index].ffn
                counts = torch.zeros(len(ffn.experts), dtype=torch.long)
                histogram[layer_index] = counts
                handle = ffn.router.register_forward_hook(hook(counts, ffn.top_k))
                stack.callback(handle.remove)
        for domain, batch in batches.items():
            logits = model.forward_neural(batch[:, :-1])[0]
            logits_by_domain[domain] = logits
            results[domain] = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten()).item() / math.log(2)
    results["aggregate"] = sum(WEIGHTS[domain] * results[domain] / 100 for domain in DOMAINS)
    routes = {str(layer): dict(assignments=values.tolist(), fractions=(values.double() / values.sum()).tolist())
              for layer, values in histogram.items()}
    return results, logits_by_domain, routes


@torch.inference_mode()
def replay(model, output, seed):
    runtime = NexusExpanseUnified(model.eval(), CompactBigram.restore(b"BG01"))
    source = runtime.snapshot(snapshot_quant="int8")
    standard = NexusExpanseUnified.restore(source)
    fast = NexusExpanseUnified.restore(source, fast_decode=True, fast_kv_cache=True)
    raw = bytes(range(CONTEXT + 17))
    differences = []
    for byte in raw:
        differences.append((standard.step(byte, adapt=False).mixed - fast.step(byte, adapt=False).mixed)
                           .abs().max().item())
    kv_bytes = standard.stream.tensor_bytes
    warm, evidence = snapshot_checks(standard, snapshot_quant="int8")
    resumed = NexusExpanseUnified.restore(warm, fast_decode=True, fast_kv_cache=True)
    ordinary = NexusExpanseUnified.restore(warm)
    cursor_parity = max((resumed.step(byte, adapt=False).mixed - ordinary.step(byte, adapt=False).mixed)
                        .abs().max().item() for byte in b"\x00\xffupcycle")
    repack = NexusExpanseUnified.restore(warm).snapshot(snapshot_quant="int8") == warm
    (output / f"seed-{seed}.int8").write_bytes(source)
    return dict(**evidence, cold_bytes=len(source), cold_sha256=sha(source), warm_sha256=sha(warm),
                kv_bytes=kv_bytes, standard_fast_max_diff=max(differences),
                cursor_standard_fast_max_diff=cursor_parity, exact_repack=repack)


def run_seed(seed, fit, check, output):
    torch.manual_seed(seed)
    parent = NexusExpanseByteCore(**CONFIG)
    pretrain = train(parent, train_batches(fit, seed, 0), .002)
    parent.eval()
    parent_runtime = NexusExpanseUnified(parent, CompactBigram.restore(b"BG01"))
    parent_snapshot = parent_runtime.snapshot(snapshot_quant="fp32")
    (output / f"seed-{seed}-dense-parent.fp32").write_bytes(parent_snapshot)
    original = state_hash(parent)
    control = NexusExpanseUnified.restore(parent_snapshot).backbone
    identical = upcycle_dense_to_moe(parent, **OPTIONS)
    treatment = upcycle_dense_to_moe(parent, **OPTIONS, **JITTER, seed=seed)
    assert state_hash(control) == state_hash(parent) == original
    before, base_logits, _ = score(control, check)
    same, same_logits, _ = score(identical, check)
    noisy, _, _ = score(treatment, check)
    shock = max((base_logits[d] - same_logits[d]).abs().max().item() for d in DOMAINS)

    batches = list(train_batches(fit, seed, STEPS))
    arms = ((control, 0, "dense"), (treatment, WARMUP, "moe"))
    if seed % 2 == 0:
        arms = arms[::-1]
    elapsed = {name: train(arm, batches, .001, warmup) for arm, warmup, name in arms}
    dense, _, _ = score(control, check)
    moe, _, loads = score(treatment, check, loads=True)
    dense_runtime = NexusExpanseUnified(control, CompactBigram.restore(b"BG01"))
    dense_int8 = dense_runtime.snapshot(snapshot_quant="int8")
    dense_int8_runtime = NexusExpanseUnified.restore(dense_int8)
    for byte in range(CONTEXT + 17):
        dense_int8_runtime.step(byte, adapt=False)
    integrity = replay(treatment, output, seed)
    added_kv = integrity["kv_bytes"] - dense_int8_runtime.stream.tensor_bytes
    change = {domain: moe[domain] - dense[domain] for domain in (*DOMAINS, "aggregate")}
    return dict(seed=seed, parent_fp32_sha256=sha(parent_snapshot), parent_weights_sha256=original,
                base_bpb=before, zero_noise_bpb=same, training_jitter_bpb=noisy,
                initial_max_logit_diff=shock, initial_jitter_bpb_delta=noisy["aggregate"] - before["aggregate"],
                dense_bpb=dense, moe_bpb=moe, moe_minus_dense_bpb=change, expert_load=loads,
                zero_shock_pass=shock <= 1e-5 and abs(same["aggregate"] - before["aggregate"]) <= 1e-7
                and noisy["aggregate"] - before["aggregate"] <= 0.01,
                quality_pass=change["aggregate"] < 0 and max(change[d] for d in PROTECTED) <= 0.01,
                repository_protected_nonregression=all(change[d] <= 0 for d in PROTECTED),
                load_pass=all(.125 <= load <= .375 for item in loads.values() for load in item["fractions"]),
                dense_total_parameters=sum(p.numel() for p in control.parameters()), **footprint(treatment),
                added_kv_bytes=added_kv, int8_replay=integrity, dense_int8_bytes=len(dense_int8),
                dense_int8_sha256=sha(dense_int8), pretrain_mean_cpu_step_ms=1000 * statistics.mean(pretrain),
                continuation_order=[name for _, _, name in arms],
                dense_mean_cpu_step_ms=1000 * statistics.mean(elapsed["dense"]),
                moe_mean_cpu_step_ms=1000 * statistics.mean(elapsed["moe"]),
                moe_to_dense_cpu_step_time=sum(elapsed["moe"]) / sum(elapsed["dense"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if git("status", "--porcelain"):
        raise ValueError("freeze the clean runner and implementation commit before scoring")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit, check, manifest = build()
    frozen = Path(__file__).resolve().parents[1] / "docs" / "PHASE80_CORPUS_MANIFEST.json"
    if manifest != json.loads(frozen.read_text()):
        raise ValueError("corpus SHA-256 or overlap audit differs from the preregistered manifest")
    batches = check_batches(check)
    with forbid_donor_forward() as guard:
        results = []
        for seed in SEEDS:
            result = run_seed(seed, fit, batches, args.out)
            (args.out / f"seed-{seed}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            results.append(result)
        probes = run_snapshot_probes(args.out, SEEDS)
    wins = sum(row["quality_pass"] for row in results)
    repository_wins = sum(row["quality_pass"] and row["repository_protected_nonregression"] for row in results)
    shock = sum(row["zero_shock_pass"] for row in results)
    load = sum(row["load_pass"] for row in results)
    replay_ok = all(row["added_kv_bytes"] == 0 and row["int8_replay"]["exact_state"]
                    and row["int8_replay"]["exact_repack"]
                    and row["int8_replay"]["standard_fast_max_diff"] == 0
                    and row["int8_replay"]["cursor_standard_fast_max_diff"] == 0 for row in results)
    evidence = dict(implementation_sha=git("rev-parse", "HEAD"), implementation_tree=git("rev-parse", "HEAD^{tree}"),
                    parent_sha=git("rev-parse", "origin/main"), torch=str(torch.__version__),
                    corpus=manifest, math_target_fraction=.15, seeds=SEEDS, config=CONFIG, options=OPTIONS,
                    jitter=JITTER, steps_per_stage=STEPS, router_only_warmup=WARMUP,
                    held_out_target_bytes={d: batches[d][:, 1:].numel() for d in DOMAINS},
                    per_seed=results, aggregate=dict(quality_wins=wins, zero_shock_passes=shock, load_passes=load,
                        strict_protected_quality_wins=repository_wins, replay_pass=replay_ok,
                        mean_moe_minus_dense_bpb=statistics.mean(r["moe_minus_dense_bpb"]["aggregate"] for r in results),
                        mean_moe_to_dense_step_ratio=statistics.mean(r["moe_to_dense_cpu_step_time"] for r in results)),
                    prefix_probes=probes, donor_forward_calls=guard.donor_forward_calls,
                    scientific_gate="PASS" if wins >= 4 and shock == load == 5 else "FAIL",
                    repository_protected_gate="PASS" if repository_wins >= 4 else "FAIL",
                    deployment="UNVERIFIED", engineering="PENDING_FULL_SUITE_AND_FLAG_OFF_CHECK")
    (args.out / "results.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
