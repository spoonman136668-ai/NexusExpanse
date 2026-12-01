"""Frozen CPU gate for parameter-tied recurrent transformer depth."""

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
import torch.nn.functional as F

from benchmarks.prefix_causality_dev import run as prefix_probes
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.patching import CompactBigram
from nexus_expanse.unified import NexusExpanseUnified

BASE = "cf773b8f737ebd7bafa0506680fc5bf1b1e0901a"
SEEDS = (5401, 5402, 5403, 5404, 5405)
WIDTH, SIZE, STEPS, BATCH, HOLDOUT = 32, 7, 120, 12, 120
CONTEXT = 4 * SIZE * 3 + 2


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def fixtures(rng, count):
    rows, answers = [], []
    for _ in range(count):
        lookups = [rng.sample(range(SIZE), SIZE) for _ in range(4)]
        edges = [(160 + hop * SIZE + key, 160 + (hop + 1) * SIZE + value, 61)
                 for hop, mapping in enumerate(lookups) for key, value in enumerate(mapping)]
        rng.shuffle(edges)
        query = rng.randrange(SIZE)
        target = query
        for mapping in lookups:
            target = mapping[target]
        rows.append([byte for edge in edges for byte in edge] + [63, 160 + query])
        answers.append(160 + 4 * SIZE + target)
    return torch.tensor(rows), torch.tensor(answers)


def model(seed, steps):
    torch.manual_seed(seed)
    return NexusExpanseByteCore(n_layers=4, dim=WIDTH, n_heads=4, ffn_mult=2,
                               max_seq_len=CONTEXT, ffn_kind="dense", enable_skip=False,
                               dropout=0, recur_layers=2, recur_steps=steps)


def evaluate(core, batches):
    total, correct, nll = 0, 0, 0.0
    core.eval()
    with torch.inference_mode():
        for rows, answers in batches:
            logits = core.forward_neural(rows)[0][:, -1]
            total += len(answers)
            correct += int((logits.argmax(-1) == answers).sum())
            nll += float(F.cross_entropy(logits, answers, reduction="sum"))
    return dict(total=total, correct=correct, accuracy=correct / total, bpb=nll / (total * math.log(2)))


def replay(core, row):
    counts = CompactBigram.from_dense(np.zeros((256, 256), dtype="<u4"))
    runtime = NexusExpanseUnified(core, counts)
    payload = runtime.snapshot(snapshot_quant="int8")
    a, b = (NexusExpanseUnified.restore(payload, fast_decode=True) for _ in range(2))
    for item in (a, b):
        item.no_episodic = True
        item.reader.minimum_probability = 2.0
    trace = b.forward_neural(row[None])[0][0]
    exact_cache = all(torch.equal(a.stream.append(int(byte)), trace[i]) for i, byte in enumerate(row))
    a.reset_context()
    exact_int8 = all(torch.equal(a.step(int(byte), adapt=False).mixed, b.step(int(byte), adapt=False).mixed)
                     for byte in row)
    return dict(cache_exact=exact_cache, int8_exact=exact_int8, byte_alphabet=trace.shape[-1],
                snapshot_sha256=hashlib.sha256(payload).hexdigest())


def score(seed):
    started = time.perf_counter()
    arms = dict(single=model(seed, 1), recurrent=model(seed, 3))
    params = {name: sum(p.numel() for p in core.parameters()) for name, core in arms.items()}
    assert all(torch.equal(a, b) for a, b in zip(arms["single"].parameters(),
                                                arms["recurrent"].parameters(), strict=True))
    optimizers = {name: torch.optim.AdamW(core.parameters(), lr=0.003) for name, core in arms.items()}
    rng = random.Random(seed)
    heldout = random.Random(100_000 + seed)
    inputs = hashlib.sha256()
    fit_inputs = set()
    for _ in range(STEPS):
        rows, answers = fixtures(rng, BATCH)
        fit_inputs.update(tuple(row) for row in rows.tolist())
        inputs.update(rows.numpy().tobytes())
        inputs.update(answers.numpy().tobytes())
        for name, core in arms.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            logits = core.forward_neural(rows)[0][:, -1]
            loss = F.cross_entropy(logits, answers)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    batches = [fixtures(heldout, BATCH) for _ in range(HOLDOUT // BATCH)]
    for rows, answers in batches:
        assert all(tuple(row) not in fit_inputs for row in rows.tolist())
        inputs.update(rows.numpy().tobytes())
        inputs.update(answers.numpy().tobytes())
    results = {name: evaluate(core, batches) for name, core in arms.items()}
    accuracy_delta = results["recurrent"]["accuracy"] - results["single"]["accuracy"]
    bpb_delta = results["recurrent"]["bpb"] - results["single"]["bpb"]
    ratio = params["recurrent"] / params["single"]
    checks = replay(arms["recurrent"], batches[0][0][0])
    passed = (results["recurrent"]["correct"] - results["single"]["correct"] >= HOLDOUT / 10
              and bpb_delta < 0 and ratio <= 1.01 and checks["cache_exact"] and checks["int8_exact"])
    return dict(seed=seed, **results, params=params, parameter_ratio=ratio, accuracy_delta=accuracy_delta,
                bpb_delta=bpb_delta, passed=passed, **checks, input_sha256=inputs.hexdigest(),
                wall_seconds=time.perf_counter() - started)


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

            off = [] if root == baseline else ["--recur-layers", "0", "--recur-steps", "1"]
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
        raise SystemExit("expected a clean frozen candidate and v3.6.0 worktree")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with forbid_donor_forward() as guard:
        prefix = prefix_probes(recur_layers=2, recur_steps=3)
        off = parity(baseline)
        results = []
        for seed in SEEDS:
            row = score(seed)
            results.append(row)
            print(f"seed {seed}: accuracy_delta={row['accuracy_delta']:.4f} bpb_delta={row['bpb_delta']:.4f} "
                  f"exact_cache={row['cache_exact']} exact_int8={row['int8_exact']}", file=sys.stderr, flush=True)
    print(json.dumps(dict(schema="nexus-phase42-latent-depth-recurrence-dev-v1",
                          source_sha=git(ROOT, "rev-parse", "HEAD"), source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                          baseline_sha=BASE, prefix=prefix, flag_off=off, donor_forward_calls=guard.donor_forward_calls,
                          seeds=results, seeds_passed=sum(r["passed"] for r in results),
                          train_steps=STEPS, batch_size=BATCH, holdout=HOLDOUT, context=CONTEXT,
                          torch=str(torch.__version__), python=sys.version.split()[0]), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
