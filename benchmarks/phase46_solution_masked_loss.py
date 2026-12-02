"""Frozen same-data, same-step CPU comparison for solution-span loss."""

import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.prefix_causality_dev import run as probes
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.solution_loss import index_corpora, markers, selected_bytes
from nexus_expanse.unified import NexusExpanseUnified
from scripts.prepare_gpu_corpus import assert_disjoint

BASE = "631459aa8b73e2e7ee31802fbe0b2ff3cb054e9e"
SEEDS = (5801, 5802, 5803, 5804, 5805)
CONTEXT, STEPS, BATCH = 64, 120, 8
FIT, HOLDOUT = 128, 24
CPU = torch.device("cpu")
MASK = markers("Answer:", "\n\n")


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def fixtures(rng, count):
    rows = []
    for _ in range(count):
        x, y = rng.randrange(1, 4), rng.randrange(1, 4)
        suffix = f"sum={x+y}; verify:{x}+{y}={x+y} OK\n\n".encode()
        query = f" {x}+{y} Answer:".encode()
        pad = bytes(rng.choices(b"abcdefghijklmnopqrstuvwxyz", k=CONTEXT-len(suffix)-len(query)-2))
        prefix = b"Q " + pad + query
        assert len(prefix + suffix) == CONTEXT
        rows.append((prefix, suffix))
    return rows


def build(seed):
    g = scaling.Geometry(seed, 32, CONTEXT, 1, STEPS, BATCH, HOLDOUT)
    return g, scaling.model_for(g, "causal_attention_monarch", CPU)


def measure(model, data, rows):
    model.eval()
    mask = index_corpora(data, MASK)
    bits, tokens, all_bits, all_tokens = 0.0, 0, 0.0, 0
    raw = data[scaling.STREAM]
    with torch.inference_mode():
        for offset in range(0, len(rows), BATCH):
            items = [(raw, j) for j in range(offset, min(len(rows), offset+BATCH))]
            batch, keep, valid = scaling.make_batch(items, CONTEXT, CPU)
            all_bits += float(scaling.loss_for(model, batch, keep, "fp32", CPU, reduction="sum"))
            all_tokens += valid
            batch, solution, _ = scaling.make_batch(items, CONTEXT, CPU, solution_index=mask, fallback=False)
            bits += float(scaling.loss_for(model, batch, solution, "fp32", CPU, reduction="sum"))
            tokens += int(solution.sum())
        prefixes, answers = zip(*rows, strict=True)
        prefix_len = len(prefixes[0])
        tensor = torch.tensor([list(item) for item in prefixes])
        for _ in range(len(answers[0])):
            prob = model.forward_neural(tensor)[0][:, -1]
            tensor = torch.cat((tensor, prob.argmax(-1, keepdim=True)), dim=1)
    exact = sum(bytes(row) == answer for row, answer in zip(tensor[:, prefix_len:].tolist(), answers, strict=True))
    return dict(bpb=all_bits/(math.log(2)*all_tokens), solution_span_bpb=bits/(math.log(2)*tokens),
                exact=exact, total=len(rows), accuracy=exact/len(rows), solution_targets=tokens)


def replay(model, data):
    native = scaling.build_unified(model, data).snapshot(snapshot_quant="int8")
    a, b = (NexusExpanseUnified.restore(native, fast_decode=True) for _ in range(2))
    first = a.prefill(bytes(range(39)), adapt=False).mixed
    second = b.prefill(bytes(range(39)), adapt=False).mixed
    exact = torch.equal(first, second)
    for byte in bytes(range(255, 223, -1)):
        exact &= torch.equal(a.step(byte, adapt=False).mixed, b.step(byte, adapt=False).mixed)
    return dict(exact=exact, byte_alphabet=first.numel(), snapshot_sha256=hashlib.sha256(native).hexdigest())


def score(seed):
    started = time.perf_counter()
    fit = fixtures(random.Random(seed), FIT)
    held = fixtures(random.Random(100_000 + seed), HOLDOUT)
    train, test = (
        {scaling.STREAM: b"".join(prompt + response for prompt, response in rows)} for rows in (fit, held))
    # The recurring exact answer templates are deliberately shared. Full prompts
    # and exact 32-byte windows within their random question text are disjoint.
    assert not {prompt for prompt, _ in fit}.intersection(prompt for prompt, _ in held)
    assert_disjoint((prompt for prompt, _ in fit), {str(i): prompt for i, (prompt, _) in enumerate(held)})
    results, input_counts, supervised_counts = {}, {}, {}
    int8 = {}
    for name, config in (("full", None), ("masked", MASK)):
        geometry, model = build(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
        indexed = index_corpora(train, config)
        source_bytes, supervised = 0, 0
        for step in range(STEPS):
            optimizer.zero_grad(set_to_none=True)
            rows = scaling.training_rows(train, geometry, step)
            batch, keep, count = scaling.make_batch(rows, CONTEXT, CPU, solution_index=indexed)
            source_bytes += count
            supervised += selected_bytes(rows, CONTEXT, indexed) if indexed is not None else count
            scaling.update(model, optimizer, scaling.loss_for(model, batch, keep, "fp32", CPU))
        input_counts[name], supervised_counts[name] = source_bytes, supervised
        results[name] = measure(model, test, held)
        int8[name] = replay(model, train)
    assert input_counts["full"] == input_counts["masked"]
    gain = results["masked"]["accuracy"] - results["full"]["accuracy"]
    change = results["masked"]["solution_span_bpb"] - results["full"]["solution_span_bpb"]
    return dict(seed=seed, **results, accuracy_gain=gain, solution_bpb_delta=change,
                input_target_bytes=input_counts, supervised_targets=supervised_counts, int8=int8,
                passed=gain > 0 and change < 0 and all(item["exact"] for item in int8.values()),
                fit_sha256=hashlib.sha256(train[scaling.STREAM]).hexdigest(),
                holdout_sha256=hashlib.sha256(test[scaling.STREAM]).hexdigest(),
                wall_seconds=time.perf_counter()-started)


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
        snapshot, ledger, pack, train, evaluation = (
            directory / name for name in ("native.pt", "ledger.jsonl", "tasks.jsonl", "train.bin", "eval.bin"))
        training_dir = directory / "run"
        train.write_bytes(b"simple training bytes\n" * 8)
        evaluation.write_bytes(b"other evaluation text\n" * 8)
        pack.write_text(json.dumps(dict(suite="gsm8k", id="one", prompt="What is 2+3?",
                                        answer="The answer is: 5", max_bytes=32)) + "\n")
        pairs = []
        for root in (baseline, ROOT):
            snapshot.unlink(missing_ok=True)
            ledger.unlink(missing_ok=True)
            if training_dir.exists():
                shutil.rmtree(training_dir)

            def call(*args):
                return subprocess.check_output([sys.executable, "-c", CONTROL, BASE, *map(str, args)], cwd=root)

            stdout = call("train", "--device", "cpu", "--train-file", train, "--eval-file", evaluation,
                          "--directory", training_dir, "--dim", "32", "--layers", "2", "--context", "32",
                          "--epochs", "1", "--steps-per-epoch", "2", "--batch-per-domain", "1", "--eval-blocks", "1",
                          "--snapshot-quant", "int8", "--save-snapshot", snapshot)
            trained = json.loads((training_dir / "gate17.json").read_text())
            logits = call("logits", snapshot)
            ladder = call("eval-ladder", "--snapshot", snapshot, "--tasks-jsonl", pack,
                          "--ledger-jsonl", ledger, "--always-wake", "--no-episodic", "--candidates", "2")
            pairs.append(dict(train_stdout=stdout, int8_snapshot=snapshot.read_bytes(), logits=logits,
                              trained_state_sha256=trained["final_hash"].encode(), ladder_stdout=ladder,
                              ledger=ledger.read_bytes()))
        return {key: dict(exact=raw == pairs[1][key], bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
                for key, raw in pairs[0].items()}


def main(baseline):
    if (git(baseline, "rev-parse", "HEAD") != BASE or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(ROOT, "status", "--porcelain") or git(baseline, "status", "--porcelain")):
        raise SystemExit("expected clean frozen source and v3.8.0 baseline")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with forbid_donor_forward() as guard:
        prefix = probes()
        off = parity(baseline)
        rows = []
        for seed in SEEDS:
            row = score(seed)
            rows.append(row)
            print(f"{seed} pass={row['passed']} gain={row['accuracy_gain']:.4f} "
                  f"solution_bpb_delta={row['solution_bpb_delta']:.4f}", file=sys.stderr, flush=True)
    print(json.dumps(dict(schema="nexus-phase46-solution-masked-loss-dev-v1", source_sha=git(ROOT, "rev-parse", "HEAD"),
                          source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"), baseline_sha=BASE,
                          seeds=rows, seeds_passed=sum(row["passed"] for row in rows), prefix=prefix, flag_off=off,
                          donor_forward_calls=guard.donor_forward_calls, steps=STEPS, batch=BATCH, context=CONTEXT,
                          fit_records=FIT, holdout_records=HOLDOUT, torch=str(torch.__version__)), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
