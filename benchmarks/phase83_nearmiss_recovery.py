"""Frozen five-seed CPU comparison for self-generated near-miss training."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
from time import perf_counter

import torch
from torch.nn import functional as F

from benchmarks.gate17_gpu_scaling_harness import git, loss_for, recovery_inputs, shuffled_index
from benchmarks.phase65_corpus import DOMAINS, WEIGHTS, build
from benchmarks.prefix_causality_dev import run_snapshot_probes
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.jepa import state_hash
from nexus_expanse.nearmiss import RECOVERY_BYTES, NearMissSchedule, best_wrong, eligible_positions
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified

BASE = "6add32128306c4bfed0f84473e002e57605a5d7b"
SEEDS = (9501, 9502, 9503, 9504, 9505)
CONTEXT = 48
STEPS = 96
EVAL_WINDOWS = 40
CPU = torch.device("cpu")
PROTECTED = ("prose", "code", "instruction")
CONFIG = dict(n_layers=6, dim=64, n_heads=4, ffn_mult=2, ffn_kind="dense", dropout=0.0,
              enable_skip=False, max_seq_len=CONTEXT, use_sdpa=True, fixed_eval_geometry=True,
              boundary_upper_start=4, boundary_stride_cap=16)
ARM_PROB = {"A": 0., "B": .15}
RATE = .05


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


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


def evaluation_windows(corpus):
    return {domain: [raw[i * CONTEXT:(i + 1) * CONTEXT + 1]
                     for i in range(WEIGHTS[domain] * EVAL_WINDOWS // 100)]
            for domain, raw in corpus.items()}


def shared_probes(fit, windows):
    result = {}
    for domain, held in windows.items():
        unigram = Counter(fit[domain])
        bigrams = defaultdict(Counter)
        for predecessor, byte in zip(fit[domain][:-1], fit[domain][1:], strict=True):
            bigrams[predecessor][byte] += 1
        selected = []
        for index, raw in enumerate(held):
            candidates = list(eligible_positions(raw, CONTEXT))
            random.Random(f"phase83-shared:{domain}:{index}").shuffle(candidates)
            sites = []
            for position in candidates:
                if all(abs(position - old) > RECOVERY_BYTES for old in sites):
                    sites.append(position)
            for position in sorted(sites):
                counts = bigrams[raw[position - 1]]
                wrong = max((byte for byte in range(256) if byte != raw[position]),
                            key=lambda byte: (counts[byte], unigram[byte], -byte))
                selected.append(dict(window=index, position=position, clean_byte=raw[position],
                                     shared_byte=wrong, source_sha256=sha(raw)))
        if not selected:
            raise ValueError(f"no recovery probe sites in {domain}")
        result[domain] = selected
    return result


def train(model, ordered, schedule):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    times, losses, selected, slips_by_step = [], [], [], []
    for step, (batch, keep) in enumerate(ordered):
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        rng = schedule.for_step(step)
        inputs, score, slips = recovery_inputs(model, batch, keep, "fp32", CPU, rng, schedule.slip_rate)
        loss = loss_for(model, batch, score, "fp32", CPU, inputs=inputs)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite recovery training objective")
        loss.backward()
        optimizer.step()
        times.append(perf_counter() - start)
        losses.append(float(loss.detach()))
        slips_by_step.append(slips)
        if rng is not None:
            selected.append(step)
    return dict(mean_cpu_step_ms=1000 * statistics.mean(times), loss_first_12=statistics.mean(losses[:12]),
                loss_last_12=statistics.mean(losses[-12:]), selected_recovery_steps=selected,
                slipped_steps=sum(n > 0 for n in slips_by_step), injected_slips=sum(slips_by_step),
                scored_targets=sum(keep.sum().item() for _, keep in ordered) - sum(slips_by_step))


def bpb(logits, targets):
    return F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1)).item() / math.log(2)


@torch.inference_mode()
def score(model, windows, probes):
    model.eval()
    results = {metric: {} for metric in ("clean", "clean_probe", "shared", "self")}
    used = {}
    for domain, held in windows.items():
        rows = torch.tensor([list(raw) for raw in held])
        logits = model.forward_neural(rows[:, :-1])[0]
        results["clean"][domain] = bpb(logits, rows[:, 1:])
        observations = {name: [] for name in ("clean_probe", "shared", "self")}
        own_bytes = []
        for probe in probes[domain]:
            index, position = probe["window"], probe["position"]
            target = rows[index, position + 1:position + 1 + RECOVERY_BYTES]
            observations["clean_probe"].append(bpb(logits[index, position:position + RECOVERY_BYTES], target))
            own = best_wrong(logits[index, position - 1], rows[index, position]).item()
            own_bytes.append(own)
            calculated = {}
            for name, wrong in (("shared", probe["shared_byte"]), ("self", own)):
                if wrong not in calculated:
                    corrupted = rows[index:index + 1, :position + RECOVERY_BYTES].clone()
                    corrupted[0, position] = wrong
                    output = model.forward_neural(corrupted)[0][0, position:]
                    calculated[wrong] = bpb(output, target)
                observations[name].append(calculated[wrong])
        for metric, scores in observations.items():
            results[metric][domain] = statistics.mean(scores)
        used[domain] = own_bytes
    for metrics in results.values():
        metrics["aggregate"] = sum(metrics[d] * WEIGHTS[d] / 100 for d in DOMAINS)
    return results, used


@torch.inference_mode()
def replay(model, target):
    runtime = NexusExpanseUnified(model, CompactBigram.restore(b"BG01"))
    fp32 = runtime.snapshot()
    raw, checks = snapshot_checks(runtime, snapshot_quant="int8")
    target.with_suffix(".fp32").write_bytes(fp32)
    target.with_suffix(".int8").write_bytes(raw)
    ordinary = NexusExpanseUnified.restore(raw)
    fast = NexusExpanseUnified.restore(raw, fast_decode=True, fast_kv_cache=True)
    seq = bytes(range(CONTEXT + 17)) + b"\x00\xffutf-8"
    diff = max((ordinary.step(byte, adapt=False).mixed - fast.step(byte, adapt=False).mixed).abs().max().item()
               for byte in seq)
    warm = ordinary.snapshot(snapshot_quant="int8")
    return raw, dict(**checks, fp32_sha256=sha(fp32), int8_sha256=sha(raw), int8_bytes=len(raw),
                     kv_bytes=ordinary.stream.tensor_bytes, ordinary_fast_max_diff=diff,
                     exact_warm_repack=NexusExpanseUnified.restore(warm).snapshot(snapshot_quant="int8") == warm,
                     identical_warm_archives=warm == fast.snapshot(snapshot_quant="int8"))


@torch.inference_mode()
def decode_timing(archives):
    elapsed = {"A": [], "B": []}
    sample = bytes(range(CONTEXT + 17)) + b"\x00\xffutf-8"
    for order in (("A", "B"), ("B", "A"), ("A", "B"), ("B", "A")):
        for arm in order:
            runtime = NexusExpanseUnified.restore(archives[arm], fast_decode=True, fast_kv_cache=True)
            start = perf_counter()
            for byte in sample:
                runtime.step(byte, adapt=False)
            elapsed[arm].append(1e6 * (perf_counter() - start) / len(sample))
    return {k: statistics.median(v) for k, v in elapsed.items()}


def run_seed(seed, fit, held, probes, output):
    models = {}
    for arm in ARM_PROB:
        torch.manual_seed(seed)
        models[arm] = NexusExpanseByteCore(**CONFIG)
    assert state_hash(models["A"]) == state_hash(models["B"])
    matched = [(batch, torch.ones_like(batch[:, 1:], dtype=torch.bool)) for batch in batches(fit, seed)]
    order = ("A", "B") if seed % 2 else ("B", "A")
    timing = {arm: train(models[arm], matched, NearMissSchedule(ARM_PROB[arm], RATE, seed)) for arm in order}
    arms, archives = {}, {}
    for arm, model in models.items():
        outcome, self_bytes = score(model, held, probes)
        archives[arm], replay_report = replay(model, output / f"seed-{seed}-{arm}.snapshot")
        arms[arm] = dict(bpb=outcome, self_slip_bytes=self_bytes, training=timing[arm],
                         inference_parameters=sum(p.numel() for p in model.parameters()), replay=replay_report)
    wall = decode_timing(archives)
    delta = {metric: {d: arms["B"]["bpb"][metric][d] - arms["A"]["bpb"][metric][d] for d in (*DOMAINS, "aggregate")}
             for metric in arms["A"]["bpb"]}
    clean = delta["clean"]
    param_delta = arms["B"]["inference_parameters"] - arms["A"]["inference_parameters"]
    kv_delta = arms["B"]["replay"]["kv_bytes"] - arms["A"]["replay"]["kv_bytes"]
    return dict(seed=seed, arms=arms, treatment_minus_control_bpb=delta, execution_order=order,
                inference_parameter_delta=param_delta, added_kv_bytes=kv_delta,
                cpu_train_step_ratio=timing["B"]["mean_cpu_step_ms"] / timing["A"]["mean_cpu_step_ms"],
                median_fast_decode_us_per_byte=wall, cpu_fast_decode_ratio=wall["B"] / wall["A"],
                clean_non_regression=clean["aggregate"] <= .005 and all(clean[d] <= .01 for d in PROTECTED),
                strict_protected_non_regression=all(clean[d] <= 0 for d in PROTECTED),
                shared_recovery_win=delta["shared"]["aggregate"] <= -.02,
                self_recovery_win=delta["self"]["aggregate"] <= -.02,
                inference_tax_pass=param_delta == kv_delta == 0 and all(
                    a["replay"]["exact_state"] and a["replay"]["ordinary_fast_max_diff"] == 0
                    and a["replay"]["exact_warm_repack"] and a["replay"]["identical_warm_archives"] for a in arms.values()))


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
    frozen = Path(__file__).resolve().parents[1] / "docs" / "PHASE83_CORPUS_MANIFEST.json"
    if manifest != json.loads(frozen.read_text()):
        raise ValueError("corpus differs from the frozen Phase 83 manifest")
    windows = evaluation_windows(held)
    probes = shared_probes(fit, windows)
    with forbid_donor_forward() as guard:
        rows = []
        for seed in SEEDS:
            row = run_seed(seed, fit, windows, probes, args.out)
            (args.out / f"seed-{seed}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            rows.append(row)
        prefix = run_snapshot_probes(args.out, SEEDS)
    counts = {key: sum(row[key] for row in rows) for key in ("clean_non_regression", "strict_protected_non_regression",
              "shared_recovery_win", "self_recovery_win", "inference_tax_pass")}
    aggregate = dict(counts=counts, mean_bpb_deltas={metric: {d: statistics.mean(
        row["treatment_minus_control_bpb"][metric][d] for row in rows) for d in (*DOMAINS, "aggregate")}
        for metric in rows[0]["treatment_minus_control_bpb"]},
        mean_cpu_train_step_ratio=statistics.mean(row["cpu_train_step_ratio"] for row in rows),
        mean_cpu_fast_decode_ratio=statistics.mean(row["cpu_fast_decode_ratio"] for row in rows))
    aggregate["cpu_train_overhead_target_met"] = aggregate["mean_cpu_train_step_ratio"] <= 1.25
    passed = counts["clean_non_regression"] >= 4 and counts["shared_recovery_win"] >= 4 and counts["inference_tax_pass"] == 5
    evidence = dict(schema="nexus-expanse/phase83-nearmiss-recovery-dev/v1",
                    source_sha=git("rev-parse", "HEAD").decode().strip(), source_tree=git("rev-parse", "HEAD^{tree}").decode().strip(),
                    base_sha=BASE, boundary_runtime_source_sha="54c243dfbffe9a9f3efff72e38706d9640ffb7b0",
                    python=platform.python_version(), torch=str(torch.__version__), seeds=SEEDS,
                    geometry=CONFIG, steps_per_arm=STEPS, arm_step_probability=ARM_PROB, conditional_slip_rate=RATE,
                    math_target_byte_share=.15, recovery_target_bytes_per_probe=RECOVERY_BYTES,
                    primary_recovery_metric="shared_fit_bigram_slips", corpus=manifest, shared_probes=probes,
                    per_seed=rows, aggregate=aggregate, prefix_probes=prefix, donor_forward_calls=guard.donor_forward_calls,
                    scientific_gate="PASS" if passed else "FAIL",
                    repository_protected_gate="PASS" if passed and counts["strict_protected_non_regression"] >= 4 else "FAIL",
                    deployment="UNVERIFIED")
    (args.out / "results.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
