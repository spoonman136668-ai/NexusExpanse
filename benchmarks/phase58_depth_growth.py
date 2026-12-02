"""Frozen CPU comparison of 4-to-8 depth growth and compute-matched controls."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate17_gpu_scaling_harness import (
    STREAM, Geometry, build_unified, initialize_from_snapshot, loss_for, make_batch, model_for, training_rows,
)
from benchmarks.gate_custody import update
from benchmarks.phase29_vicreg_and_scaled_assimilate import corpus
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase57_harbor_bridge import parity
from benchmarks.prefix_causality_dev import run as standalone_probes
from nexus_expanse import cli
from nexus_expanse.depth_growth import grow_snapshot
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified

BASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE58_DEPTH_GROWTH_PREREG.md"
DEVICE = torch.device("cpu")
CONTEXT = 64
BATCH = 2
SCRATCH_STEPS = 32
PARENT_STEPS = 32
GROWN_STEPS = 16
FOUR_STEPS = 64


def train(seed, data, start, stop, *, depth, model=None, optimizer=None, initialization=None):
    geometry = Geometry(seed, 32, CONTEXT, 1, stop, BATCH, 32, depth, 4)
    if model is None:
        model = model_for(geometry, "causal_attention_skill", DEVICE)
    if initialization is not None:
        initialize_from_snapshot(model, initialization)
    model.train()
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    for step in range(start, stop):
        optimizer.zero_grad(set_to_none=True)
        batch, keep, _ = make_batch(training_rows(data, geometry, step), CONTEXT, DEVICE)
        loss = loss_for(model, batch, keep, "fp32", DEVICE)
        update(model, optimizer, loss)
    return model, optimizer


@torch.inference_mode()
def held_bpb(model, held):
    model.eval()
    nll = 0.
    total = 0
    for step in range(0, 32, BATCH):
        batch, keep, count = make_batch([(held, i) for i in range(step, step + BATCH)], CONTEXT, DEVICE)
        nll += float(loss_for(model, batch, keep, "fp32", DEVICE, reduction="sum"))
        total += count
    return nll / (total * math.log(2))


@torch.inference_mode()
def preservation(parent, grown, held, seed):
    checked = []
    for step in range(0, 32, BATCH):
        batch, _, _ = make_batch([(held, i) for i in range(step, step + BATCH)], CONTEXT, DEVICE)
        old = parent.forward_neural(batch[:, :-1])[0]
        new = grown.forward_neural(batch[:, :-1])[0]
        checked.append(float((old - new).abs().max()))
    max_diff = 0.
    for j in range(100):
        raw = random.Random(seed * 100 + j).randbytes(32)
        x = torch.tensor([list(raw)])
        long = grown.forward_neural(x)[0]
        short = grown.forward_neural(x[:, :13])[0]
        max_diff = max(max_diff, float((long[:, :13] - short).abs().max()))
    return max(checked), max_diff


def seed_run(seed, data, held):
    with forbid_donor_forward() as guard:
        scratch, _ = train(seed, data, 0, SCRATCH_STEPS, depth=8)
        parent, optimizer = train(seed, data, 0, PARENT_STEPS, depth=4)
        raw = build_unified(deepcopy(parent), data).snapshot()
        archive, growth = grow_snapshot(raw, 8)
        cold_parent = NexusExpanseUnified.restore(raw)
        cold_grown = NexusExpanseUnified.restore(archive)
        logit_diff, prefix = preservation(cold_parent, cold_grown, held, seed)
        parent_bpb = held_bpb(cold_parent.backbone, held)
        initial_bpb = held_bpb(cold_grown.backbone, held)
        grown, _ = train(seed, data, PARENT_STEPS, PARENT_STEPS + GROWN_STEPS, depth=8, initialization=cold_grown)
        four, _ = train(seed, data, PARENT_STEPS, FOUR_STEPS, depth=4, model=parent, optimizer=optimizer)
        scratch_bpb, grown_bpb, four_bpb = [held_bpb(model, held) for model in (scratch, grown, four)]
        packed, checks = snapshot_checks(build_unified(grown, data), snapshot_quant="int8")
        native = NexusExpanseUnified.restore(packed)
        exact = (packed == native.snapshot(snapshot_quant="int8") and checks["exact_state"]
                 and checks["round_trip_probabilities"] == 0 and not any(checks["parity"].values()))
        donors = guard.donor_forward_calls + growth["donor_forward_calls"]
    invariant = (logit_diff <= 1e-6 and parent_bpb == initial_bpb and prefix == 0 and exact and donors == 0)
    won = grown_bpb < min(scratch_bpb, four_bpb)
    return dict(seed=seed, scratch_8_bpb=scratch_bpb, grown_8_bpb=grown_bpb, continued_4_bpb=four_bpb,
                parent_bpb=parent_bpb, grown_step_zero_bpb=initial_bpb, max_logit_diff=logit_diff,
                prefix_max_diff=prefix, prefix_probes=100, exact_int8_replay=exact,
                donor_forward_calls=donors, invariants_passed=invariant, beat_both_controls=won, passed=invariant and won)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    out, release = args.out.resolve(), args.release.resolve()
    if (git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(release, "rev-parse", "HEAD") != BASE or git(release, "status", "--porcelain")
            or out.is_relative_to(ROOT) or out.exists()):
        parser.error("use a clean frozen child commit, clean release checkout, and new external output")
    source = git(ROOT, "rev-parse", "HEAD")
    binding = dict(source_commit=source, source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   release_commit=BASE, prereg_sha256=digest(PROTOCOL))
    atomic(out.with_suffix(".intent.json"), binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit, held, _ = corpus()
    prefix = standalone_probes()
    with tempfile.TemporaryDirectory(prefix="phase58-") as directory:
        work = Path(directory)
        snapshot = work / "model.pt"
        snapshot.write_bytes(cli.default_model().snapshot(snapshot_quant="int8"))
        controlled = parity(work, release, snapshot)
        rows = []
        for seed in range(7001, 7006):
            row = seed_run(seed, {STREAM: fit}, held)
            rows.append(row)
            print(json.dumps(row), flush=True)
    wins = sum(row["passed"] for row in rows)
    shared = all(controlled.values()) and prefix["max_diff"] == 0 and not prefix["fails"]
    passed = wins >= 4 and shared and all(row["invariants_passed"] for row in rows)
    atomic(out, dict(schema="nexus-phase58-depth-growth-dev-v1", **binding, seeds=rows,
                     gate="PASS" if passed else "FAIL", wins=wins, controlled_flag_off=controlled,
                     standalone_prefix=prefix, steps=dict(scratch_8=SCRATCH_STEPS, continue_4=FOUR_STEPS,
                                                          parent_4=PARENT_STEPS, grown_8=GROWN_STEPS),
                     layer_passes=dict(scratch_8=8 * SCRATCH_STEPS, continue_4=4 * FOUR_STEPS,
                                       growth=4 * PARENT_STEPS + 8 * GROWN_STEPS),
                     batch_size=BATCH, context=CONTEXT))


if __name__ == "__main__":
    main()
