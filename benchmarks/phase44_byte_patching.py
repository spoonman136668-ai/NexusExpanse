"""Frozen attention-budget CPU gate for causal fixed-stride byte patches."""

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

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks.prefix_causality_dev import run as probes
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.patching import CompactBigram
from nexus_expanse.unified import NexusExpanseUnified

BASE = "64ff464b538acfe754526cefc0539d561d5a366a"
SEEDS = (5601, 5602, 5603, 5604, 5605)
WINDOW, STEPS, BATCH, HOLDOUT = 64, 120, 8, 96
KEYS, VALUES = tuple(range(160, 164)), tuple(range(176, 184))


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def fixtures(rng):
    length = rng.randrange(128, 225)
    rows, expected = [], []
    for _ in range(BATCH):
        raw = [rng.randrange(32) for _ in range(length)]
        keys = rng.sample(KEYS, len(KEYS))
        values = rng.sample(VALUES, len(KEYS))
        for i, (key, value) in enumerate(zip(keys, values, strict=True)):
            start = 4 + i*4
            raw[start:start+4] = [145, key, value, 147]
        query = rng.randrange(len(keys))
        raw[-2:] = [146, keys[query]]
        rows.append(raw)
        expected.append(values[query])
    return torch.tensor(rows), torch.tensor(expected)


def build(seed, patch_size):
    torch.manual_seed(seed)
    model = NexusExpanseByteCore(n_layers=4, dim=64, n_heads=4, ffn_mult=2,
                               max_seq_len=WINDOW * patch_size, ffn_kind="dense", enable_skip=False,
                               dropout=0, patch_size=patch_size, untied_readout=patch_size == 1)
    if patch_size == 1:
        # Put the residual parameter budget into an active baseline FFN.
        top = model.layers[-1].ffn
        top.fc1 = nn.Linear(64, 164)
        top.fc2 = nn.Linear(164, 64)
    return model


def logits(model, rows):
    return model.forward_neural(rows[:, -model.max_seq_len:])[0][:, -1]


def measure(model, batches):
    total, correct, loss = 0, 0, 0.0
    # No dropout. Preserve the differentiable full-sequence kernel shape.
    with torch.no_grad():
        for raw, target in batches:
            scores = logits(model, raw)
            correct += int((scores.argmax(-1) == target).sum())
            loss += float(F.cross_entropy(scores, target, reduction="sum"))
            total += len(target)
    return dict(correct=correct, total=total, accuracy=correct/total, bpb=loss/(total*math.log(2)))


def replay(model, row):
    counts = CompactBigram.from_dense(np.zeros((256, 256), dtype="<u4"))
    raw = NexusExpanseUnified(model.eval(), counts).snapshot(snapshot_quant="int8")
    a, b = (NexusExpanseUnified.restore(raw, fast_decode=True) for _ in range(2))
    sequence = row.tolist()
    reference = b.forward_neural(row[None])[0][0]
    same = torch.equal(torch.stack([a.stream.append(byte) for byte in sequence]), reference)
    entries = a.stream.global_entries
    assert entries <= len(sequence)//4 + 1
    a.reset_context()
    a.prefill(bytes(sequence))
    b = NexusExpanseUnified.restore(a.snapshot(snapshot_quant="int8"))
    exact = all(torch.equal(a.step(byte, adapt=False).mixed, b.step(byte, adapt=False).mixed)
                for byte in range(96))
    return dict(cache_exact=same, int8_exact=exact, byte_alphabet=reference.shape[-1],
                prompt_bytes=len(sequence), global_entries=entries, global_capacity=a.stream.global_cache.limit,
                global_kv_bytes=sum(t.numel()*t.element_size() for pair in a.stream.global_cache.kv for t in pair))


def score(seed):
    start = time.perf_counter()
    fit, holdout = random.Random(seed), random.Random(seed + 100_000)
    arms = dict(flat=build(seed, 1), patched=build(seed, 4))
    params = {name: sum(p.numel() for p in model.parameters()) for name, model in arms.items()}
    assert abs(params["patched"] / params["flat"] - 1) <= .001
    opts = {name: torch.optim.AdamW(model.parameters(), lr=.003) for name, model in arms.items()}
    ranges = {"min": 256, "max": 0}
    digest = hashlib.sha256()
    observed = set()

    def bind(batch):
        raw, labels = batch
        digest.update(raw.numpy().tobytes())
        digest.update(labels.numpy().tobytes())
        ranges["min"] = min(ranges["min"], raw.shape[1])
        ranges["max"] = max(ranges["max"], raw.shape[1])
        return (tuple(row) for row in raw.tolist())

    for _ in range(STEPS):
        raw, target = batch = fixtures(fit)
        observed.update(bind(batch))
        for name, model in arms.items():
            opt = opts[name]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(logits(model, raw), target).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
    batches = [fixtures(holdout) for _ in range(HOLDOUT // BATCH)]
    for batch in batches:
        assert all(row not in observed for row in bind(batch))
    scores = {name: measure(model, batches) for name, model in arms.items()}
    flat, patched = scores["flat"], scores["patched"]
    gain = patched["accuracy"] - flat["accuracy"]
    bpb = patched["bpb"] - flat["bpb"]
    checks = replay(arms["patched"], batches[0][0][0])
    return dict(seed=seed, **scores, gain=gain, bpb_delta=bpb, parameters=params,
                input_sha256=digest.hexdigest(), lengths=ranges, **checks,
                passed=gain >= .20 and bpb < 0 and checks["cache_exact"] and checks["int8_exact"],
                wall_seconds=time.perf_counter()-start)


CONTROL = r"""
from itertools import count
from types import SimpleNamespace
import sys, torch
from nexus_expanse import cli
from nexus_expanse.unified import NexusExpanseUnified
clock = count()
cli.time = SimpleNamespace(perf_counter=lambda: float(next(clock)))
git = cli.scaling.git
def controlled_git(*args):
    return sys.argv[1].encode() + b'\n' if args == ('rev-parse', '--verify', 'HEAD') else git(*args)
cli.scaling.git = controlled_git
if sys.argv[2] == 'logits':
    model = NexusExpanseUnified.restore(open(sys.argv[3], 'rb').read())
    logits = model.forward_neural(torch.arange(32)[None])[0]
    sys.stdout.buffer.write(logits.detach().numpy().tobytes())
else:
    cli.main(sys.argv[2:])
"""


def parity(baseline):
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        snapshot, ledger, pack = (directory / name for name in ("native.pt", "ledger.jsonl", "tasks.jsonl"))
        pack.write_text(json.dumps(dict(suite="gsm8k", id="one", prompt="What is 2+3?",
                                        answer="The answer is: 5", max_bytes=32)) + "\n")
        pairs = []
        for root in (baseline, ROOT):
            snapshot.unlink(missing_ok=True)
            ledger.unlink(missing_ok=True)

            def call(*args):
                return subprocess.check_output([sys.executable, "-c", CONTROL, BASE, *map(str, args)], cwd=root)

            off = [] if root == baseline else ["--patch-size", "1"]
            stdout = call("verify", "--snapshot-quant", "int8", "--save-snapshot", snapshot, *off)
            logits = call("logits", snapshot)
            ladder = call("eval-ladder", "--snapshot", snapshot, "--tasks-jsonl", pack,
                          "--ledger-jsonl", ledger, "--always-wake", "--no-episodic", "--candidates", "2")
            pairs.append(dict(verify_stdout=stdout, int8_snapshot=snapshot.read_bytes(),
                              logits=logits, ladder_stdout=ladder, ledger=ledger.read_bytes()))
        return {k: dict(exact=a == pairs[1][k], bytes=len(a), sha256=hashlib.sha256(a).hexdigest())
                for k, a in pairs[0].items()}


def main(baseline):
    if (git(baseline, "rev-parse", "HEAD") != BASE or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(ROOT, "status", "--porcelain") or git(baseline, "status", "--porcelain")):
        raise SystemExit("expected clean committed source and v3.7.0 baseline")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with forbid_donor_forward() as guard:
        prefix = probes(patch_size=4)
        off = parity(baseline)
        rows = []
        for seed in SEEDS:
            row = score(seed)
            rows.append(row)
            print(f"{seed} gain={row['gain']:.4f}, bpb_delta={row['bpb_delta']:.4f}, "
                  f"exact_cache={row['cache_exact']}, exact_int8={row['int8_exact']}", file=sys.stderr, flush=True)
    print(json.dumps(dict(schema="nexus-phase44-causal-byte-patching-dev-v1",
                          source_sha=git(ROOT, "rev-parse", "HEAD"), source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                          baseline_sha=BASE, seeds=rows, seeds_passed=sum(row["passed"] for row in rows),
                          prefix=prefix, flag_off=off, donor_forward_calls=guard.donor_forward_calls,
                          global_window=WINDOW, steps=STEPS, batch_size=BATCH, holdout_per_seed=HOLDOUT,
                          torch=str(torch.__version__)), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
