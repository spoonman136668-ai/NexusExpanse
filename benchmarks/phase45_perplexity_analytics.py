"""Five-seed CPU qualification of raw byte likelihood, routing and local analytics."""

from contextlib import redirect_stdout
import hashlib
import io
import json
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
from torch.nn import functional as F

from benchmarks.prefix_causality_dev import run as probes
from nexus_expanse import analytics_proxy, cli, perplexity
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.eval_ladder import pack_from_rows
from nexus_expanse.patching import CompactBigram
from nexus_expanse.specialist_bank import pack_bank
from nexus_expanse.unified import NexusExpanseUnified
from scripts.prepare_gpu_corpus import assert_disjoint

BASE = "64ff464b538acfe754526cefc0539d561d5a366a"
SEEDS = (5701, 5702, 5703, 5704, 5705)
STEPS, BATCH, CONTEXT = 24, 8, 32


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def build(seed):
    torch.manual_seed(seed)
    return NexusExpanseByteCore(n_layers=2, dim=32, n_heads=4, ffn_mult=2, max_seq_len=CONTEXT,
                               ffn_kind="dense", enable_skip=False, dropout=0)


def fit_snapshot(seed, train=None):
    core = build(seed)
    counts = np.zeros((256, 256), dtype="<u4")
    if train is not None:
        values = np.asarray(list(train), dtype=np.uint8)
        np.add.at(counts, (values[:-1], values[1:]), 1)
        targets = torch.tensor(list(train)).view(STEPS, BATCH, CONTEXT + 1)
        optimizer = torch.optim.AdamW(core.parameters(), lr=0.004)
        for batch in targets:
            optimizer.zero_grad(set_to_none=True)
            logits = core.forward_neural(batch[:, :-1])[0]
            F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten()).backward()
            optimizer.step()
    runtime = NexusExpanseUnified(core.eval(), CompactBigram.from_dense(counts))
    return runtime.snapshot(snapshot_quant="int8")


def fixtures(seed):
    fit, holdout = random.Random(seed), random.Random(seed + 100000)
    training, rows = {}, []
    for index, domain in enumerate(perplexity.DOMAINS):
        alphabet = tuple(range(8+index*24, 16+index*24))
        training[domain] = bytes(fit.choices(alphabet, k=STEPS * BATCH * (CONTEXT + 1)))
        prompt = bytes(holdout.choices(alphabet, k=24))
        target = bytes(holdout.choices(alphabet, k=32+index))
        rows.append(dict(id=domain, domain=domain, prompt_hex=prompt.hex(), continuation_hex=target.hex()))
    assert_disjoint(training.values(), {row["id"]: bytes.fromhex(row["prompt_hex"] + row["continuation_hex"])
                                       for row in rows})
    return training, rows


def invoke(pack, *options):
    output = io.StringIO()
    with redirect_stdout(output):
        cli.main(["eval-perplexity", "--pack-jsonl", str(pack), "--always-wake", "--no-episodic", *map(str, options)])
    row = json.loads(output.getvalue())
    row.pop("wall_seconds")
    return row


def truth_table():
    all_good, all_bad = 0, 0
    for _, task in pack_from_rows(analytics_proxy.rows()).tasks:
        fixture = analytics_proxy.FIXTURES[task.category]
        all_good += task.verify(json.dumps(fixture.expected).encode()).passed
        for bad in (json.dumps(fixture.trap).encode(), b'{"answer":true}', b'{"answer":9999}',
                    b'{"answer":1,"answer":1}', b'{"answer":1} and another claim', b'null'):
            all_bad += not task.verify(bad).passed
    return dict(accepted=all_good, rejected=all_bad, positive_total=6, negative_total=36)


def score(seed, directory):
    started = time.perf_counter()
    train, rows = fixtures(seed)
    files = {}
    for domain, data in train.items():
        path = directory / f"{domain}.pt"
        path.write_bytes(fit_snapshot(seed, data))
        files[domain] = path
    base, pack, bank = (directory / name for name in ("untrained.pt", "score.jsonl", "bank.json"))
    base.write_bytes(fit_snapshot(seed))
    pack.write_text("".join(json.dumps(row) + "\n" for row in rows))
    pack_bank(bank, [f"{name}={path}" for name, path in files.items()])
    baseline = invoke(pack, "--snapshot", base)
    individual = {name: invoke(pack, "--snapshot", path) for name, path in files.items()}
    routed = invoke(pack, "--specialist-bank", bank, "--route-mode", "prompt_bpb")
    cold = invoke(pack, "--specialist-bank", bank, "--route-mode", "prompt_bpb")
    correct = all(all(individual[name]["domains"][name][metric] < baseline["domains"][name][metric]
                      for metric in ("bpb", "byte_ppl", "eq_4b_token_ppl")) for name in files)
    better = all(routed["overall"]["byte_ppl"] < row["overall"]["byte_ppl"] for row in individual.values())
    exact = routed == cold
    donor = sum(row["donor_forward_calls"] for row in (*individual.values(), baseline, routed, cold))
    return dict(seed=seed, all_specialists_separated=correct, bank_beats_every_specialist=better,
                int8_exact=exact, donor_forward_calls=donor, baseline=baseline, individual=individual, bank=routed,
                fit_sha256={name: hashlib.sha256(data).hexdigest() for name, data in train.items()},
                fixture_truth_table=truth_table(), passed=correct and better and exact and donor == 0,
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
        snapshot, ledger, pack = (directory / name for name in ("native.pt", "ledger.jsonl", "tasks.jsonl"))
        pack.write_text(json.dumps(dict(suite="gsm8k", id="one", prompt="What is 2+3?",
                                        answer="The answer is: 5", max_bytes=32)) + "\n")
        pairs = []
        for root in (baseline, ROOT):
            snapshot.unlink(missing_ok=True)
            ledger.unlink(missing_ok=True)

            def call(*args):
                return subprocess.check_output([sys.executable, "-c", CONTROL, BASE, *map(str, args)], cwd=root)

            stdout = call("verify", "--snapshot-quant", "int8", "--save-snapshot", snapshot)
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
        prefix = probes()
        off = parity(baseline)
        results = []
        for seed in SEEDS:
            with tempfile.TemporaryDirectory() as temp:
                row = score(seed, Path(temp))
            results.append(row)
            print(f"{seed} pass={row['passed']} routed_ppl={row['bank']['overall']['byte_ppl']:.5f}",
                  file=sys.stderr, flush=True)
    print(json.dumps(dict(schema="nexus-phase45-perplexity-and-analytics-eval-dev-v1",
                          source_sha=git(ROOT, "rev-parse", "HEAD"), source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                          baseline_sha=BASE, seeds=results, seeds_passed=sum(row["passed"] for row in results),
                          prefix=prefix, flag_off=off, donor_forward_calls=guard.donor_forward_calls,
                          steps=STEPS, batch=BATCH, context=CONTEXT, torch=str(torch.__version__)), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
