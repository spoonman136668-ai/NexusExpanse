"""Frozen CPU comparison of persistent delta memory and a bounded same-parameter control."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.prefix_causality_dev import run as prefix_probes
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.patching import CompactBigram
from nexus_expanse.unified import NexusExpanseUnified
from test_phase41_fast_weight_memory import prototype

SEEDS = (5301, 5302, 5303, 5304, 5305)
WINDOW, LENGTH, STEPS, BATCH, HOLDOUT = 64, 256, 80, 8, 96
KEYS = tuple(range(160, 164))
VALUES = tuple(range(176, 184))


def fixtures(rng, count, short):
    tokens, positions, targets = [], [], []
    for _ in range(count):
        raw = [rng.randrange(32) for _ in range(LENGTH)]
        order = rng.sample(KEYS, len(KEYS))
        # Values are independent of key and change on every stream.
        values = rng.sample(VALUES, len(KEYS))
        for offset, (key, value) in enumerate(zip(order, values, strict=True)):
            start = 8 + 5 * offset
            raw[start:start+3] = [145, key, value]
        pos = rng.randrange(45, 60) if short else rng.randrange(205, 249)
        which = rng.randrange(len(KEYS))
        raw[pos-1:pos+1] = [146, order[which]]
        tokens.append(raw)
        positions.append(pos)
        targets.append(values[which])
    return tuple(torch.tensor(items) for items in (tokens, positions, targets))


def prediction(model, batch, horizon):
    tokens, positions, targets = batch
    full = model.forward_neural(tokens, memory_reset_interval=horizon)[0]
    return full[torch.arange(len(targets)), positions], targets


def measure(model, batches, horizon):
    total, matches, nll = 0, 0, 0.
    with torch.no_grad():
        for batch in batches:
            logits, targets = prediction(model, batch, horizon)
            nll += float(F.cross_entropy(logits, targets, reduction="sum"))
            matches += int((logits.argmax(-1) == targets).sum())
            total += targets.numel()
    return dict(correct=matches, total=total, accuracy=matches / total, bpb=nll / (math.log(2) * total))


def score(seed):
    started = time.perf_counter()
    persistent = prototype(seed, context=WINDOW, rank=16)
    control = deepcopy(persistent)
    arms = ((persistent, 0), (control, WINDOW))
    optimizers = [torch.optim.AdamW(model.parameters(), lr=0.003) for model, _ in arms]
    training = random.Random(seed)
    all_inputs = hashlib.sha256()
    for step in range(STEPS):
        batch = fixtures(training, BATCH, short=bool(step % 2))
        for tensor in batch:
            all_inputs.update(tensor.numpy().tobytes())
        for (model, horizon), optimizer in zip(arms, optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            logits, targets = prediction(model, batch, horizon)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    holdout = random.Random(seed + 100_000)
    evaluation = {name: [fixtures(holdout, BATCH, short) for _ in range(HOLDOUT // BATCH)]
                  for name, short in (("out", False), ("in", True))}
    for batches in evaluation.values():
        for batch in batches:
            for tensor in batch:
                all_inputs.update(tensor.numpy().tobytes())
    results = {name: {key: measure(model, batches, horizon) for key, batches in evaluation.items()}
               for name, (model, horizon) in zip(("fast", "control"), arms, strict=True)}
    fast, baseline = results["fast"], results["control"]
    delta_acc = fast["out"]["accuracy"] - baseline["out"]["accuracy"]
    delta_bpb = fast["out"]["bpb"] - baseline["out"]["bpb"]
    delta_short = fast["in"]["bpb"] - baseline["in"]["bpb"]
    counts = CompactBigram.from_dense(np.zeros((256, 256), dtype="<u4"))
    runtime = NexusExpanseUnified(persistent.eval(), counts)
    native = runtime.snapshot(snapshot_quant="int8")
    first = NexusExpanseUnified.restore(native)
    first.reader.minimum_probability = 2.0
    for byte in evaluation["out"][0][0][0, :WINDOW + 7].tolist():
        first.step(byte, adapt=False)
    second = NexusExpanseUnified.restore(first.snapshot(snapshot_quant="int8"))
    second.reader.minimum_probability = 2.0
    exact = all(torch.equal(first.step(byte, adapt=False).mixed, second.step(byte, adapt=False).mixed)
                for byte in range(17))
    return dict(seed=seed, **results, delta_accuracy=delta_acc, delta_out_bpb=delta_bpb,
                delta_in_bpb=delta_short, pass_gate=delta_acc >= 0.20 and delta_bpb < 0 and delta_short <= 0.05,
                int8_replay_exact=exact, int8_snapshot_sha256=hashlib.sha256(native).hexdigest(),
                input_sha256=all_inputs.hexdigest(), train_parameters=sum(p.numel() for p in persistent.parameters()),
                elapsed_seconds=time.perf_counter() - started)


def parity(base):
    import os
    with tempfile.TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "model.pt"
        outputs = []
        for root, options in ((base, []), (ROOT, ["--fast-weight-layers", "0"])):
            report = subprocess.check_output([sys.executable, "-m", "nexus_expanse.cli", "verify",
                                              "--snapshot-quant", "int8", "--save-snapshot", str(snapshot),
                                              *options], cwd=root, env=os.environ)
            trace = subprocess.check_output(
                [sys.executable, "-c",
                 "import sys, torch; from nexus_expanse.unified import NexusExpanseUnified;"
                 "model=NexusExpanseUnified.restore(open(sys.argv[1],'rb').read());"
                 "sys.stdout.buffer.write(model.forward_neural(torch.arange(32)[None])[0].detach().numpy().tobytes())",
                 str(snapshot)], cwd=root)
            outputs.append((report, snapshot.read_bytes(), trace))
            snapshot.unlink()
            if root == ROOT:
                enabled = Path(tmp) / "enabled.pt"
                subprocess.run([sys.executable, "-m", "nexus_expanse.cli", "verify",
                                "--fast-weight-layers", "1", "--snapshot-quant", "int8",
                                "--save-snapshot", str(enabled)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
                active, restored = (NexusExpanseUnified.restore(enabled.read_bytes()) for _ in range(2))
                for item in (active, restored):
                    item.reader.minimum_probability = 2.0
                exact = True
                for val in range(72):
                    exact &= torch.equal(active.step(val, adapt=False).mixed, restored.step(val, adapt=False).mixed)
        return dict(flag_off_cli_exact=outputs[0][0] == outputs[1][0],
                    flag_off_snapshot_exact=outputs[0][1] == outputs[1][1],
                    flag_off_logits_exact=outputs[0][2] == outputs[1][2], int8_exact=exact,
                    byte_alphabet=int(active.backbone.emb.num_embeddings))


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    base = args.baseline.resolve()
    if git(base, "rev-parse", "HEAD") != git(ROOT, "rev-parse", "v3.6.0^{commit}"):
        raise SystemExit("wrong v3.6.0 baseline")
    if git(ROOT, "status", "--porcelain") or git(base, "status", "--porcelain"):
        raise SystemExit("expected a clean candidate and release checkout")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with forbid_donor_forward() as guard:
        prefix = prefix_probes(fast_weight_layers=1, fast_weight_dim=16)
        checks = parity(base)
        stream = prototype(100, context=WINDOW, rank=16).eval().new_kv_cache()
        footprints = {}
        for i in range(4096):
            stream.append(i % 256)
            if i + 1 in (512, 2048, 4096):
                footprints[i+1] = dict(memory_bytes=stream.memory_bytes, total_cache_bytes=stream.tensor_bytes)
        seeds = []
        for seed in SEEDS:
            result = score(seed)
            seeds.append(result)
            print(f"seed {seed}: pass={result['pass_gate']}, "
                  f"out_gain={result['delta_accuracy']:.4f}, in_bpb_delta={result['delta_in_bpb']:.4f}",
                  file=sys.stderr, flush=True)
    print(json.dumps(dict(schema="nexus-phase41-fast-weight-memory-dev-v1",
                          source_sha=git(ROOT, "rev-parse", "HEAD"), tree_sha=git(ROOT, "rev-parse", "HEAD^{tree}"),
                          baseline_sha=git(base, "rev-parse", "HEAD"), prefix_probes=prefix["seeds"], prefix_max_diff=prefix["max_diff"],
                          donor_forward_calls=guard.donor_forward_calls, footprint=footprints, **checks,
                          parameter_matched=True, window=WINDOW, length=LENGTH, steps=STEPS,
                          batch=BATCH, holdout_per_condition=HOLDOUT, seeds=seeds,
                          seeds_passed=sum(row["pass_gate"] for row in seeds),
                          torch=str(torch.__version__), python=sys.version.split()[0]), indent=2))


if __name__ == "__main__":
    main()
