"""Frozen five-seed CPU gate for selective byte loss."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase54_wsd_ema import verify
from benchmarks.phase55_epistemic_memory import git
from benchmarks.prefix_causality_dev import run as standalone_probes
from nexus_expanse.unified import NexusExpanseUnified

BASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE59_TOP_LOSS_AND_FUSED_ADAMW_PREREG.md"
CONTEXT = 64
EPOCHS = 2
STEPS = 64
BATCH = 4
EVAL_BLOCKS = 32
PROFILE = """
import json, sys, time
from benchmarks import gate17_gpu_scaling_harness as training
from nexus_expanse import cli

path, *args = sys.argv[1:]
loss_for, update = training.loss_for, training.update
samples = []
started = None

def timed_loss(model, *args, **kwargs):
    global started
    if model.training:
        started = time.perf_counter_ns()
    return loss_for(model, *args, **kwargs)

def timed_update(*args, **kwargs):
    result = update(*args, **kwargs)
    samples.append(time.perf_counter_ns() - started)
    return result

training.loss_for = timed_loss
training.update = timed_update
cli.main(args)
with open(path, 'w') as destination:
    json.dump(samples, destination)
"""


def bytes_for(ids):
    rows = []
    boiler = (b"    # standard header\n" * 2)[:31] + b"\n"
    for ident in ids:
        a, b = ident % 17, (ident * 3) % 19
        label = chr(65 + (a + b) % 4)
        fact = f"id={ident:03d} a={a:02d} b={b:02d} s={a+b:02d} key={label}".encode()
        rows.append(boiler + fact.ljust(31) + b"\n")
    raw = b"".join(rows) + b" "
    assert len(raw) == CONTEXT * len(rows) + 1
    return raw


def execute(root, options, *, profile=None):
    env = dict(os.environ, PYTHONHASHSEED="0")
    env.pop("PYTHONPATH", None)
    env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    command = ["-m", "nexus_expanse.cli"] if profile is None else ["-c", PROFILE, str(profile)]
    result = subprocess.run([sys.executable, *command, *map(str, options)], cwd=root, env=env,
                            check=True, capture_output=True, text=True, timeout=120)
    return result.stdout


def arm(work, fit, held, seed, fraction, *, root=ROOT, optimizer="adamw", resume=False, timed=False):
    work.mkdir()
    snapshot = work / "trained.pt"
    directory = work / "run"
    command = ["train", "--train-file", fit, "--eval-file", held, "--directory", directory,
               "--device", "cpu", "--skill-backbone", "--dim", 32, "--context", CONTEXT,
               "--epochs", EPOCHS, "--steps-per-epoch", STEPS, "--batch-per-domain", BATCH,
               "--eval-blocks", EVAL_BLOCKS, "--seed", seed, "--optimizer", optimizer,
               "--epoch-limit", 1 if resume else EPOCHS]
    if fraction is not None:
        command += ["--loss-top-k-frac", fraction]
    if resume:
        execute(root, command)
        command += ["--until-complete"]
    profile = work / "profile.json" if timed else None
    stdout = execute(root, [*command, "--save-snapshot", snapshot, "--snapshot-quant", "int8"], profile=profile)
    steps = json.loads(profile.read_bytes()) if profile else None
    if steps is not None and (len(steps) != EPOCHS * STEPS or min(steps) <= 0):
        raise ValueError("missing optimizer step timing evidence")
    report = json.loads((directory / "gate17.json").read_bytes())
    return snapshot, report, stdout, steps


@torch.inference_mode()
def held_scores(snapshot, record, held):
    model = NexusExpanseUnified.restore(snapshot.read_bytes()).backbone.eval()
    model.load_state_dict(torch.load(snapshot.parent / "run" / record["checkpoint"], weights_only=True))
    records = torch.tensor([list(held[i * CONTEXT:(i + 1) * CONTEXT + 1]) for i in range(EVAL_BLOCKS)])
    full = []
    for batch in records.split(BATCH):
        logits = model.forward_neural(batch[:, :-1])[0]
        full.append(F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten(), reduction="none")
                    .reshape(-1, CONTEXT).double())
    losses = torch.cat(full)
    # Last target in each window comes from the next record. Informative bytes are offsets 32..63.
    return float(losses.mean() / math.log(2)), float(losses[:, 31:63].mean() / math.log(2))


def _stable(value):
    if isinstance(value, list):
        return [_stable(item) for item in value]
    if isinstance(value, dict):
        metadata = ("seconds", "wall", "bytes_per_second", "git_commit", "source_sha",
                    "peak_rss", "worker_pid", "saved_snapshot")
        return {key: _stable(item) for key, item in value.items()
                if key not in ("tree", "cold_peak_rss_bytes") and not any(field in key for field in metadata)}
    return value


def train_compatibility(work, release, fit, held):
    tasks = work / "tasks.jsonl"
    tasks.write_text('{"suite":"gsm8k","id":"parity","prompt":"One plus one?","answer":"2","max_bytes":8}\n')
    results = {}
    for optimizer in ("adamw", "muon"):
        compared = []
        for label, root, fraction in (("release", release, None), ("phase59", ROOT, 1.0)):
            run = work / f"{optimizer}-{label}"
            snapshot, record, stdout, _ = arm(run, fit, held, 7100, fraction, root=root, optimizer=optimizer)
            ledger = run / "ledger.jsonl"
            board = execute(root, ("eval-ladder", "--snapshot", snapshot, "--tasks-jsonl", tasks,
                                   "--candidates", 4, "--ledger-jsonl", ledger))
            # Epoch progress lines carry their duration. Preserve the rest of each line.
            progress = [line.rsplit(" ", 1)[0] if line.startswith("gate17 epoch ") else line
                        for line in stdout.splitlines()[:-1]]
            normalized = [progress, _stable(json.loads(stdout.splitlines()[-1])), _stable(record),
                          _stable(json.loads(board)), _stable(json.loads(ledger.read_bytes()))]
            checkpoints = tuple((run / "run" / f"gate17-epoch-{i:02d}.pt").read_bytes() for i in range(1, EPOCHS + 1))
            neural = (run / "run" / record["checkpoint"]).read_bytes()
            compared.append((snapshot.read_bytes(), checkpoints, neural, json.dumps(normalized).encode()))
        results[optimizer] = compared[0] == compared[1]
    return results


def seed_run(work, fit, held, seed):
    arms = {}
    for fraction in ((1.0, .6) if seed % 2 else (.6, 1.0)):
        arms[fraction] = arm(work / f"{seed}-{fraction}", fit, held, seed, fraction, timed=True)
    baseline, control, control_out, control_steps = arms[1.0]
    filtered, trained, selected_out, filtered_steps = arms[.6]
    resume, cold, cold_out, _ = arm(work / f"{seed}-resume", fit, held, seed, .6, resume=True)
    replay = (filtered.read_bytes() == resume.read_bytes() and trained["checkpoint_sha256"] == cold["checkpoint_sha256"]
              and [row["sha256"] for row in trained["epochs"]] == [row["sha256"] for row in cold["epochs"]])
    params, prefix, int8 = verify(filtered, seed)
    native = NexusExpanseUnified.restore(filtered.read_bytes())
    exact_int8 = (native.snapshot(snapshot_quant="int8") == filtered.read_bytes()
                  and int8["exact_state"] and int8["round_trip_probabilities"] == 0 and not any(int8["parity"].values()))
    delta = params - sum(p.numel() for p in NexusExpanseUnified.restore(baseline.read_bytes()).backbone.parameters())
    raw_held = held.read_bytes()
    full_bpb, full_info = held_scores(baseline, control, raw_held)
    top_bpb, top_info = held_scores(filtered, trained, raw_held)
    baseline_ms = sum(control_steps) / len(control_steps) / 1e6
    filtered_ms = sum(filtered_steps) / len(filtered_steps) / 1e6
    ratio = filtered_ms / baseline_ms
    donors = sum(json.loads(text.splitlines()[-1])["donor_forward_calls"]
                 for text in (control_out, selected_out, cold_out))
    invariant = delta == 0 and prefix == 0 and replay and exact_int8 and donors == 0
    passed = invariant and ratio <= 1.10 and top_bpb - full_bpb <= .02 and top_info < full_info
    return dict(seed=seed, baseline_overall_bpb=full_bpb, selective_overall_bpb=top_bpb,
                baseline_informative_bpb=full_info, selective_informative_bpb=top_info,
                overall_delta=top_bpb-full_bpb, informative_delta=top_info-full_info,
                baseline_step_ms=baseline_ms, selective_step_ms=filtered_ms, wall_ratio=ratio,
                delta_params=delta, prefix_max_diff=prefix, prefix_probes=100, exact_resume=replay,
                exact_int8_replay=exact_int8, donor_forward_calls=donors,
                invariants_passed=invariant, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    out, release = args.out.resolve(), args.release.resolve()
    if (git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(release, "rev-parse", "HEAD") != BASE or git(release, "status", "--porcelain")
            or out.is_relative_to(ROOT) or out.exists()):
        parser.error("use a clean frozen Phase 59 child, clean release checkout and new external output")
    binding = dict(source_commit=git(ROOT, "rev-parse", "HEAD"), source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   release_commit=BASE, prereg_sha256=digest(PROTOCOL))
    atomic(out.with_suffix(".intent.json"), binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prefix = standalone_probes()
    with tempfile.TemporaryDirectory(prefix="phase59-") as tmp:
        work = Path(tmp)
        fit, held = work / "fit", work / "held"
        fit.write_bytes(bytes_for(range(512)))
        held.write_bytes(bytes_for(range(700, 796)))
        corpora = dict(fit_sha256=digest(fit), held_sha256=digest(held))
        parity = train_compatibility(work, release, fit, held)
        rows = []
        for seed in range(7101, 7106):
            row = seed_run(work, fit, held, seed)
            print(json.dumps(row), flush=True)
            rows.append(row)
    wins = sum(row["passed"] for row in rows)
    passed = (wins >= 4 and all(row["invariants_passed"] for row in rows)
              and all(parity.values()) and prefix["max_diff"] == 0 and not prefix["fails"])
    atomic(out, dict(schema="nexus-phase59-top-loss-fused-adamw-dev-v1", **binding, **corpora, seeds=rows,
                     gate="PASS" if passed else "FAIL", wins=wins, controlled_flag_off=parity,
                     standalone_prefix=prefix, optimizer_steps=EPOCHS * STEPS))


if __name__ == "__main__":
    main()
