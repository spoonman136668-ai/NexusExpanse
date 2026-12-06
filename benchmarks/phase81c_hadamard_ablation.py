"""Phase 81c CPU ablation using Phase 81 data, training and scoring."""

import argparse
import json
import platform
import statistics
from pathlib import Path

import torch

from benchmarks.phase65_corpus import DOMAINS, WEIGHTS, build
from benchmarks.phase81_holographic_folding import (
    CONFIG, FOLDING, PROTECTED, SEEDS, STEPS, evaluation_batches, git, orthogonality,
    replay, score, sha, train, training_batches,
)
from benchmarks.prefix_causality_dev import run_snapshot_probes
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward

BASE = "2f2557f349b0af1aa2c2d57cbcbd0c5e85bac4a8"
REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO / "docs/PHASE81_CORPUS_MANIFEST.json"
REFERENCE = REPO / "evidence/phase81-holographic-weight-folding-dev-001.json"
ARMS = {"A": {}, "B": dict(holographic_modes=1),
        "C": FOLDING}
PAIRS = {"B_vs_A": ("B", "A"), "C_vs_A": ("C", "A"), "B_vs_C": ("B", "C")}


def compare_reference(row, original):
    checks = {}
    for current, previous in (("A", "dense"), ("C", "folded")):
        arm = row["arms"][current]
        old = original[f"{previous}_replay"]
        checks[current] = dict(
            bpb_exact=arm["bpb"] == original[f"{previous}_bpb"],
            int8_sha256_exact=arm["replay"]["int8_sha256"] == old["int8_sha256"],
            fp32_sha256_exact=arm["replay"]["fp32_sha256"] == old["fp32_sha256"],
        )
    checks["C"]["mode_load_exact"] = row["arms"]["C"]["mode_load"] == original["mode_load"]
    return checks


def run_seed(seed, fit, check, output):
    models = {}
    for arm, options in ARMS.items():
        torch.manual_seed(seed)
        models[arm] = NexusExpanseByteCore(**CONFIG, **options, holographic_seed=seed)
    initial = models["A"].state_dict()
    for model in (models["B"], models["C"]):
        state = model.state_dict()
        assert all(torch.equal(tensor, state[name]) for name, tensor in initial.items())

    batches = list(training_batches(fit, seed))
    order = ("A", "B", "C") if seed % 2 else ("C", "B", "A")
    elapsed = {arm: train(models[arm], batches) for arm in order}
    arms = {}
    for arm, model in models.items():
        bpb, modes = score(model, check)
        quant, fp32 = replay(model, output / f"seed-{seed}-{arm}.int8")
        (output / f"seed-{seed}-{arm}.fp32").write_bytes(fp32)
        params = dict(model.named_parameters())
        arms[arm] = dict(bpb=bpb, mode_load=modes, replay=quant, cpu_mean_step_ms=elapsed[arm],
                         parameters=sum(t.numel() for t in params.values()),
                         router_parameters=sum(t.numel() for k, t in params.items() if ".ffn.router." in k),
                         router_buffer_elements=sum(t.numel() for k, t in model.named_buffers()
                                                    if k.endswith((".ffn.router_bias", ".ffn._load"))))

    dense = arms["A"]
    pairs = {
        pair: {domain: arms[left]["bpb"][domain] - arms[right]["bpb"][domain]
               for domain in (*DOMAINS, "aggregate")}
        for pair, (left, right) in PAIRS.items()
    }
    step_ratios = {pair: elapsed[left] / elapsed[right] for pair, (left, right) in PAIRS.items()}
    for arm in arms.values():
        arm["parameter_overhead_vs_dense"] = (arm["parameters"] - dense["parameters"]) / dense["parameters"]
        arm["added_kv_bytes_vs_dense"] = arm["replay"]["kv_bytes"] - dense["replay"]["kv_bytes"]
    pure, delta = arms["B"], pairs["B_vs_A"]
    assert pure["parameters"] - dense["parameters"] == 2 * CONFIG["dim"] * (
        CONFIG["n_layers"] - CONFIG["boundary_upper_start"])
    assert pure["router_parameters"] == pure["router_buffer_elements"] == 0
    return dict(seed=seed, arms=arms, bpb_deltas=pairs, cpu_step_time_ratios=step_ratios, execution_order=order,
                b_aggregate_win=delta["aggregate"] < 0,
                b_protected_pass=all(delta[d] <= .01 for d in PROTECTED),
                b_matched_win=delta["aggregate"] < 0 and all(delta[d] <= .01 for d in PROTECTED),
                b_strict_matched_win=delta["aggregate"] < 0 and all(delta[d] <= 0 for d in PROTECTED),
                b_footprint_pass=pure["parameter_overhead_vs_dense"] <= .01 and pure["added_kv_bytes_vs_dense"] == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = git("rev-parse", "HEAD")
    if git("status", "--porcelain") or git("merge-base", BASE, source) != BASE:
        raise ValueError("run from a clean Phase 81-derived preregistered checkout")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit, held, manifest = build()
    if manifest != json.loads(CORPUS.read_text()):
        raise ValueError("corpus differs from the frozen Phase 81 manifest")
    reference = json.loads(REFERENCE.read_text())
    check = evaluation_batches(held)
    with forbid_donor_forward() as guard:
        rows = []
        for ref in reference["per_seed"]:
            row = run_seed(ref["seed"], fit, check, args.out)
            row["phase81_replication"] = compare_reference(row, ref)
            (args.out / f"seed-{ref['seed']}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            rows.append(row)
        if tuple(row["seed"] for row in rows) != SEEDS:
            raise ValueError("Phase 81 seed order does not match the frozen sequence")
        prefix = run_snapshot_probes(args.out, SEEDS, {arm: "seed-{seed}-" + arm + ".int8" for arm in ARMS})

    counts = {key: sum(row[key] for row in rows) for key in (
        "b_aggregate_win", "b_protected_pass", "b_matched_win", "b_strict_matched_win", "b_footprint_pass")}
    mean_bpb = {pair: {d: statistics.mean(row["bpb_deltas"][pair][d] for row in rows)
                       for d in (*DOMAINS, "aggregate")} for pair in PAIRS}
    mean_time = {pair: statistics.mean(row["cpu_step_time_ratios"][pair] for row in rows) for pair in PAIRS}
    replication = all(all(checks.values()) for row in rows for checks in row["phase81_replication"].values())
    gate = "UNVERIFIED" if not replication else "PASS" if counts["b_matched_win"] >= 4 and (
        counts["b_footprint_pass"] == 5) else "FAIL"
    result = dict(schema="nexus-expanse/phase81c-hadamard-ablation-dev/v1",
                  source_sha=source, source_tree=git("rev-parse", "HEAD^{tree}"),
                  base_sha=BASE, phase81_receipt_sha256=sha(REFERENCE.read_bytes()),
                  python=platform.python_version(), torch=str(torch.__version__), machine=platform.machine(),
                  seeds=SEEDS, geometry=CONFIG, arms=ARMS, steps_per_arm=STEPS, corpus=manifest,
                  math_target_byte_share=WEIGHTS["math"] / 100,
                  held_out_target_bytes={d: t[:, 1:].numel() for d, t in check.items()},
                  prefix_probes=prefix, fwht=orthogonality(), donor_forward_calls=guard.donor_forward_calls,
                  per_seed=rows, aggregate=dict(counts=counts, mean_bpb_deltas=mean_bpb, mean_cpu_step_time_ratios=mean_time,
                                                phase81_reference_exact=replication),
                  gate_criteria=dict(min_matched_wins=4, max_protected_bpb_regression=.01,
                                     max_parameter_overhead=.01, max_added_kv_bytes=0),
                  scientific_gate=gate, strict_repository_gate="PASS" if replication and (
                      counts["b_strict_matched_win"] >= 4 and counts["b_footprint_pass"] == 5) else "FAIL",
                  deployment="UNVERIFIED")
    (args.out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
