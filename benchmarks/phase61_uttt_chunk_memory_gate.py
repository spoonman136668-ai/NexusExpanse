"""Run the frozen Phase 61 offline long-distance recall comparison."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase57_harbor_bridge import parity
from benchmarks.prefix_causality_dev import run_uttt
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.uttt import stream_forward

BASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PREREG = ROOT / "docs/PHASE61_UTTT_CHUNK_MEMORY_PREREG.md"
SEEDS = range(7301, 7306)
WINDOW = 8
STEPS = 48
BATCH = 8


def fixtures(seed, partition, batch_index, distance):
    """Two domains with independent, balanced values and unrelated fillers."""
    rng = random.Random(f"phase61:{seed}:{partition}:{batch_index}")
    inputs, targets = [], []
    for row in range(BATCH):
        domain = row % 2
        keys = rng.sample(range(16, 32), 2)
        values = rng.sample(range(64, 80), 2)
        if domain == 0:
            history = [1, keys[0], values[0], 2]
            query = [3, keys[0], 4]
            target = values[0]
        else:
            history = [5, keys[0], values[0], 6, keys[1], values[1], 7]
            key = rng.randrange(2)
            query = [8, keys[key], 9]
            target = values[key]
        span = distance - len(query) + 1
        history.extend(rng.choices(range(128, 256), k=span))
        inputs.append(([0] * (4 if domain == 0 else 1)) + history + query)
        targets.append(target)
    return torch.tensor(inputs), torch.tensor(targets)


def make_model(seed, enabled):
    options = dict(uttt_chunk_size=4, uttt_dim=8, uttt_layers=2) if enabled else {}
    torch.manual_seed(seed)
    return NexusExpanseByteCore(
        dim=32, n_layers=2, n_heads=4, max_seq_len=WINDOW, dropout=0.0,
        ffn_mult=2, enable_skip=False, **options,
    )


def score_arm(seed, enabled):
    model = make_model(seed, enabled)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    fit = [fixtures(seed, "fit", index, (2 + index % 3) * WINDOW) for index in range(STEPS)]
    check = [fixtures(seed, "check", index, (2 + index % 3) * WINDOW) for index in range(12)]
    start = time.perf_counter()
    for tokens, targets in fit:
        optimizer.zero_grad(set_to_none=True)
        logits, _ = stream_forward(model, tokens)
        F.cross_entropy(logits[:, -1], targets).backward()
        optimizer.step()
    train_seconds = time.perf_counter() - start
    model.eval()
    by_domain = [dict(correct=0, rows=0, nll=0.0) for _ in range(2)]
    start = time.perf_counter()
    with torch.inference_mode():
        for tokens, targets in check:
            logits, _ = stream_forward(model, tokens)
            final = logits[:, -1]
            for domain, metrics in enumerate(by_domain):
                predictions = final[domain::2]
                expected = targets[domain::2]
                metrics["correct"] += int((predictions.argmax(-1) == expected).sum())
                metrics["rows"] += expected.numel()
                metrics["nll"] += float(F.cross_entropy(predictions, expected, reduction="sum"))
    eval_seconds = time.perf_counter() - start
    correct = sum(row["correct"] for row in by_domain)
    total = sum(row["rows"] for row in by_domain)
    bpb = sum(row["nll"] for row in by_domain) / (total * math.log(2))
    for row in by_domain:
        row["target_bpb"] = row.pop("nll") / (row["rows"] * math.log(2))
    return model, dict(exact_matches=correct, tasks=total, accuracy=correct / total, target_bpb=bpb,
                       by_domain=dict(needle=by_domain[0], variable_binding=by_domain[1]),
                       train_seconds=train_seconds, eval_seconds=eval_seconds)


def cli_parity(work, release, env):
    compare = """
import sys
import torch
from pathlib import Path
from nexus_expanse.cli import default_model
runtime = default_model()
root = Path(sys.argv[1])
tokens = torch.arange(8).reshape(1, -1)
with torch.inference_mode():
    torch.save(runtime.forward_neural(tokens)[0], root / 'logits.pt')
(root / 'fp32.pt').write_bytes(runtime.snapshot())
(root / 'int8.pt').write_bytes(runtime.snapshot(snapshot_quant='int8'))
"""
    paths = [work / name for name in ("release", "phase61")]
    for repo, destination in zip((release, ROOT), paths, strict=True):
        destination.mkdir()
        subprocess.run([sys.executable, "-c", compare, str(destination)], cwd=repo, env=env, check=True)
    result = {name: (paths[0] / name).read_bytes() == (paths[1] / name).read_bytes()
              for name in ("logits.pt", "fp32.pt", "int8.pt")}
    snapshot = paths[0] / "int8.pt"
    result.update(parity(work, release, snapshot))
    rows = []
    for repo, destination in zip((release, ROOT), paths, strict=True):
        ledger = destination / "ledger.jsonl"
        subprocess.run([sys.executable, "-m", "nexus_expanse.cli", "eval-ladder",
                        "--snapshot", str(snapshot), "--tasks-jsonl", str(work / "tasks.jsonl"),
                        "--ledger-jsonl", str(ledger), "--candidates", "4"],
                       cwd=repo, env=env, check=True, stdout=subprocess.DEVNULL)
        row = json.loads(ledger.read_text())
        for name in ("wall_ms", "wall_seconds", "prefill_ms", "ms_per_byte", "bytes_per_second",
                     "git_commit_sha"):
            row.pop(name, None)
        rows.append(json.dumps(row, allow_nan=False).encode())
    result["ledger"] = rows[0] == rows[1]
    return result


@torch.inference_mode()
def verification(model):
    runtime = default_model()
    raw, checks = snapshot_checks(NexusExpanseUnified(model, runtime.reader.counts), snapshot_quant="int8")
    ordinary, cached = [NexusExpanseUnified.restore(raw, fast_kv_cache=fast) for fast in (False, True)]
    raw_bytes = bytes(range(256)) * 16
    full = ordinary.forward_neural(torch.tensor([list(raw_bytes[:23])]))[0][0]
    memory = {}
    parity_exact = True
    for index, byte in enumerate(raw_bytes, start=1):
        output = cached.stream.append(byte)
        if index <= len(full):
            parity_exact &= torch.equal(output, full[index - 1]) and torch.equal(output, ordinary.stream.append(byte))
        if index in (512, 2048, 4096):
            memory[str(index)] = dict(fast_weights_and_pending_bytes=cached.stream.memory_bytes,
                                      all_cache_tensor_bytes=cached.stream.tensor_bytes)
    return dict(snapshot_sha256=hashlib.sha256(raw).hexdigest(), checks=checks,
                cached_full_exact=parity_exact, int8_repack_exact=ordinary_snapshot(raw) == raw,
                bytes_at_observations=memory, fixed_memory=len({tuple(row.values()) for row in memory.values()}) == 1)


def ordinary_snapshot(raw):
    return NexusExpanseUnified.restore(raw).snapshot(snapshot_quant="int8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    out, release = args.out.resolve(), args.release.resolve()
    if (git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(release, "rev-parse", "HEAD") != BASE or git(release, "status", "--porcelain")
            or out.is_relative_to(ROOT) or out.exists() or out.with_suffix(".intent.json").exists()):
        parser.error("use a clean frozen child commit, clean release checkout, and new external output")
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0")
    binding = dict(source_commit=git(ROOT, "rev-parse", "HEAD"), source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   release_commit=BASE, prereg_sha256=digest(PREREG), runner_sha256=digest(Path(__file__)))
    atomic(out.with_suffix(".intent.json"), binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="phase61-") as temporary:
        flag_off = cli_parity(Path(temporary), release, os.environ.copy())
    prefix = run_uttt()
    rows = []
    with forbid_donor_forward() as guard:
        for seed in SEEDS:
            order = (False, True) if seed % 2 else (True, False)
            arms = {enabled: score_arm(seed, enabled) for enabled in order}
            _, control = arms[False]
            model, enabled = arms[True]
            trained = verification(model)
            recall_delta = enabled["accuracy"] - control["accuracy"]
            bpb_delta = enabled["target_bpb"] - control["target_bpb"]
            train_ratio = enabled["train_seconds"] / control["train_seconds"]
            eval_ratio = enabled["eval_seconds"] / control["eval_seconds"]
            row = dict(seed=seed, baseline=control, uttt=enabled, recall_gain=recall_delta,
                       target_bpb_delta=bpb_delta, train_ratio=train_ratio, eval_ratio=eval_ratio, **trained)
            row["passed"] = all((recall_delta >= 0.20, bpb_delta < 0, train_ratio <= 1.15, eval_ratio <= 1.15,
                                 trained["cached_full_exact"], trained["fixed_memory"],
                                 trained["int8_repack_exact"], all(flag_off.values()), prefix["max_diff"] == 0.0,
                                 guard.donor_forward_calls == 0))
            rows.append(row)
            print(json.dumps({key: row[key] for key in ("seed", "recall_gain", "target_bpb_delta",
                                                         "train_ratio", "eval_ratio", "passed")}), flush=True)
    passes = sum(row["passed"] for row in rows)
    atomic(out, dict(schema="nexus-phase61-uttt-chunk-memory-dev-v1", **binding, device="cpu",
                     torch=str(torch.__version__), threads=1, prefix=prefix, flag_off=flag_off, rows=rows,
                     donor_forward_calls=guard.donor_forward_calls, seeds_passed=passes,
                     measured_gate="PASS" if passes >= 4 else "FAIL"))


if __name__ == "__main__":
    main()
