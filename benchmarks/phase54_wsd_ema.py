"""Frozen five-seed CPU comparison of WSD plus EMA against cosine."""

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate17_gpu_scaling_harness import git
from benchmarks.phase29_vicreg_and_scaled_assimilate import corpus
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch

BASE = "b7109c1ada5a462376fbf3ddaab6e2929dbcb397"
PROTOCOL = "docs/PHASE54_WSD_EMA_PREREG.md"


def arm(directory, fit, check, seed, active, *, sliced=False, root=ROOT, optimizer="adamw"):
    directory.mkdir()
    run, snapshot = directory / "run", directory / "snapshot.pt"
    options = ["--device", "cpu", "--skill-backbone", "--dim", "32", "--context", "64",
               "--epochs", "2", "--steps-per-epoch", "64", "--batch-per-domain", "4",
               "--eval-blocks", "32", "--seed", str(seed), "--lr-schedule", "wsd" if active else "cosine",
               "--optimizer", optimizer, "--directory", str(run), "--train-file", str(fit),
               "--eval-file", str(check), "--epoch-limit", "1" if sliced else "2"]
    if active:
        options += ["--ema-decay", "0.98"]
    command = [sys.executable, "-m", "nexus_expanse.cli", "train", *options]
    if sliced:
        subprocess.run(command, cwd=root, check=True, capture_output=True)
        command += ["--until-complete"]
    command += ["--save-snapshot", str(snapshot), "--snapshot-quant", "int8"]
    completed = subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
    final = json.loads(completed.stdout.splitlines()[-1])
    record = json.loads((run / "gate17.json").read_bytes())
    return snapshot, record, final


def bpb(record):
    domains = record["fresh_evaluation"]["validation"].values()
    return sum(row["bpb"] * row["target_bytes"] for row in domains) / sum(row["target_bytes"] for row in domains)


def verify(snapshot, seed):
    raw = snapshot.read_bytes()
    model = NexusExpanseUnified.restore(raw)
    parameters = sum(p.numel() for p in model.backbone.parameters())
    _, checks = snapshot_checks(model)
    engine = VerifiedByteSearch(raw, always_wake=True, no_episodic=True)
    max_diff = 0.0
    for probe in range(100):
        prefix = random.Random(seed * 100 + probe).randbytes(4)
        a = engine.forecast_trace(b"probe", prefix + b"A")[:5]
        b = engine.forecast_trace(b"probe", prefix + b"B")[:5]
        max_diff = max(max_diff, float((a - b).abs().max()))
    return parameters, max_diff, checks


def run(root):
    fit, check = root / "fit", root / "check"
    train, held, _ = corpus()
    fit.write_bytes(train)
    check.write_bytes(held)
    rows = []
    for seed in range(6601, 6606):
        arms = {}
        for active in ((False, True) if seed % 2 else (True, False)):
            arms[active] = arm(root / f"{seed}-{active}", fit, check, seed, active)
        baseline, control, control_export = arms[False]
        treatment, trained, export = arms[True]
        resumed, cold, cold_export = arm(root / f"{seed}-resume", fit, check, seed, True, sliced=True)
        exact_resume = (treatment.read_bytes() == resumed.read_bytes() and
                        trained["checkpoint_sha256"] == cold["checkpoint_sha256"] and
                        [row["sha256"] for row in trained["epochs"]] == [row["sha256"] for row in cold["epochs"]])
        params, prefix, int8 = verify(treatment, seed)
        control_params = sum(p.numel() for p in NexusExpanseUnified.restore(baseline.read_bytes()).backbone.parameters())
        delta = params - control_params
        ratio = trained["training_seconds"] / control["training_seconds"]
        donors = sum(row["donor_forward_calls"] for row in (control_export, export, cold_export))
        control_bpb, treatment_bpb = bpb(control), bpb(trained)
        passed = (treatment_bpb < control_bpb and ratio <= 1.15 and delta == 0 and exact_resume
                  and prefix == 0.0 and int8["exact_state"] and int8["round_trip_probabilities"] == 0.0
                  and not any(int8["parity"].values()) and donors == 0)
        rows.append(dict(seed=seed, baseline_bpb=control_bpb, wsd_ema_bpb=treatment_bpb,
                         baseline_seconds=control["training_seconds"], wsd_ema_seconds=trained["training_seconds"],
                         time_ratio=ratio, delta_params=delta, exact_resume=exact_resume, prefix_max_diff=prefix,
                         int8=int8, donor_forward_calls=donors, passed=passed,
                         baseline_sha256=digest(baseline), wsd_ema_sha256=digest(treatment)))
        print(json.dumps(rows[-1]), flush=True)
    return dict(seeds=rows, fit_sha256=digest(fit), held_sha256=digest(check))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    head = git("rev-parse", "HEAD").decode().strip()
    if (git("status", "--porcelain") or git("rev-parse", "HEAD^").decode().strip() != BASE or
            out.is_relative_to(ROOT) or out.exists()):
        parser.error("use a clean frozen Phase 54 commit and a new external output")
    binding = dict(source_commit=head, source_tree=git("rev-parse", "HEAD^{tree}").decode().strip(),
                   prereg_sha256=digest(ROOT / PROTOCOL))
    atomic(out.with_suffix(".intent.json"), binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="phase54-") as tmp:
        receipt = run(Path(tmp))
    wins = sum(row["passed"] for row in receipt["seeds"])
    atomic(out, dict(schema="nexus-phase54-wsd-ema-v1", **binding, **receipt,
                     torch=str(torch.__version__), wins=wins, gate="PASS" if wins >= 4 else "FAIL"))


if __name__ == "__main__":
    main()
