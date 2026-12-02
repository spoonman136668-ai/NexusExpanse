"""Frozen CPU gate for opt-in Muon training."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.phase13_warmstart_train import build_corpus, frozen_data
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.muon import DEFAULT_MUON_LR, DEFAULT_MUON_MOMENTUM, MuonAdamW
from nexus_expanse.verified_search import VerifiedByteSearch, ungraded_candidate
from scripts.prepare_gpu_corpus import GRAM_BYTES, CorpusOverlapError, assert_disjoint, grams

BASE = "c22f7a4f4aa9e592ad00a341ad8a046df7205f56"
ORIGINAL_FREEZE = "b13696f02bf02240638786c0a7b393cda89f784c"
SEEDS = tuple(range(6001, 6006))
CPU = torch.device("cpu")
STEPS, EVAL_INTERVAL = 160, 16


def optimizer_for(model, name):
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=scaling.DEFAULT_LR, weight_decay=0.01)
    return MuonAdamW(model, lr=scaling.DEFAULT_LR, muon_lr=DEFAULT_MUON_LR, momentum=DEFAULT_MUON_MOMENTUM)


def save_state(model, optimizer):
    out = BytesIO()
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state()), out)
    return out.getvalue()


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    return 0


@torch.inference_mode()
def validation(model, geometry, evaluation):
    model.eval()
    loss, size = 0.0, 0
    for data in evaluation.values():
        for index in range(min(geometry.eval_blocks, scaling.block_count(data, geometry.context))):
            batch, keep, count = scaling.make_batch([(data, index)], geometry.context, CPU)
            loss += float(scaling.loss_for(model, batch, keep, "fp32", CPU, reduction="sum"))
            size += count
    model.train()
    return dict(bpb=loss / (math.log(2) * size), target_bytes=size)


def int8_replay(model, train, seed):
    snapshot = scaling.build_unified(model.eval(), train).snapshot(snapshot_quant="int8")

    def run():
        engine = VerifiedByteSearch(snapshot, always_wake=True, no_episodic=True)
        prompt = b"def double(x):"
        forecasts = engine.forecast_trace(prompt, bytes(range(256)))
        search = engine.run(prompt, ungraded_candidate, candidates=8, stop_bytes=b"\0\0", max_bytes=12, seed=seed)
        proposals = [(item.raw, item.logprob.hex()) for item in search.candidates]
        return forecasts.view(torch.int64), proposals, search.donor_forward_calls

    a, b = run(), run()
    return dict(exact=torch.equal(a[0], b[0]) and a[1] == b[1], alphabet=a[0].shape[-1],
                donor_forward_calls=a[2] + b[2], snapshot_sha256=sha256(snapshot).hexdigest())


def train_arm(name, geometry, train, evaluation):
    def build():
        model = scaling.model_for(geometry, "causal_attention_skill", CPU)
        return model, optimizer_for(model, name)

    def step(model, optimizer, index):
        rows = scaling.training_rows(train, geometry, index)
        batch, keep, count = scaling.make_batch(rows, geometry.context, CPU)
        optimizer.zero_grad(set_to_none=True)
        loss = scaling.update(model, optimizer, scaling.loss_for(model, batch, keep, "fp32", CPU))
        return loss, count

    model, optimizer = build()
    losses, held = [], []
    target_bytes = 0
    for index in range(STEPS):
        loss, count = step(model, optimizer, index)
        target_bytes += count
        losses.append(loss)
        if (index + 1) % EVAL_INTERVAL == 0:
            held.append(dict(step=index+1, **validation(model, geometry, evaluation)))
        if index + 1 == STEPS // 2:
            halfway = save_state(model, optimizer)
    final = save_state(model, optimizer)
    final_hash = scaling.state_hash(model)
    adamw_state, muon_state = ((optimizer.adamw.state, optimizer.muon.state) if name == "muon"
                               else (optimizer.state, {}))
    optimizer_footprint = dict(adamw=tensor_bytes(adamw_state), muon=tensor_bytes(muon_state))
    optimizer_footprint["total"] = sum(optimizer_footprint.values())
    fresh, resumed = build()
    checkpoint = torch.load(BytesIO(halfway), weights_only=True, map_location=CPU)
    fresh.load_state_dict(checkpoint["model"])
    resumed.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["rng"])
    tail = [step(fresh, resumed, index)[0] for index in range(STEPS // 2, STEPS)]
    exact_resume = tail == losses[STEPS // 2:] and save_state(fresh, resumed) == final
    return dict(validation=held, target_bytes=target_bytes, final_state_sha256=final_hash,
                optimizer_state_bytes=optimizer_footprint, exact_resume=exact_resume,
                int8=int8_replay(model, train, geometry.seed))


def read_corpus(corpus, seed):
    try:
        provenance = build_corpus(corpus, seed)
    except CorpusOverlapError:
        # The generator writes all six streams before enforcing split isolation.
        _, provenance = frozen_data(seed)
    train, evaluation = ({domain: (corpus / f"{domain}-{split}.bin").read_bytes()
                          for domain in scaling.DOMAINS} for split in ("train", "eval"))
    train_grams = {gram for data in train.values() for gram in grams(data)}
    dropped = {}
    for domain, raw in evaluation.items():
        kept = b""
        for start in range(0, len(raw), 64):
            chunk = raw[start:start + 64]
            if all(gram not in train_grams for gram in grams(kept[-(GRAM_BYTES - 1):] + chunk)):
                kept += chunk
        if len(kept) < 24 * 32 + 1:
            raise ValueError("decontaminated held-out stream lacks the frozen 24 evaluation blocks")
        evaluation[domain] = kept
        dropped[domain] = len(raw) - len(kept)
    assert_disjoint(train.values(), evaluation)
    return train, evaluation, provenance, dropped


def score(seed, directory):
    train, evaluation, provenance, dropped = read_corpus(directory / "corpus", seed)
    geometry = scaling.Geometry(seed, 32, 32, 5, 32, 1, 24)
    with forbid_donor_forward() as guard:
        arms = {name: train_arm(name, geometry, train, evaluation) for name in ("adamw", "muon")}
    baseline, muon = arms["adamw"], arms["muon"]
    adamw_final = baseline["validation"][-1]["bpb"]
    delta = muon["validation"][-1]["bpb"] - adamw_final
    first_match = next((row["step"] for row in muon["validation"] if row["bpb"] <= adamw_final), None)
    science = delta < 0 and (delta <= -0.02 or first_match is not None and first_match <= STEPS * 0.8)
    lower_state = muon["optimizer_state_bytes"]["total"] < baseline["optimizer_state_bytes"]["total"]
    engineering = (guard.donor_forward_calls == 0 and baseline["target_bytes"] == muon["target_bytes"]
                   and all(a["target_bytes"] == b["target_bytes"]
                           for a, b in zip(baseline["validation"], muon["validation"], strict=True))
                   and all(a["exact_resume"] and a["int8"]["exact"] and a["int8"]["alphabet"] == 256
                           and a["int8"]["donor_forward_calls"] == 0 for a in arms.values()))
    return dict(seed=seed, arms=arms, bpb_delta=delta, first_muon_step_at_adamw_final_bpb=first_match,
                lower_optimizer_state=lower_state, engineering=engineering,
                passed=engineering and science and lower_state, donor_forward_calls=guard.donor_forward_calls,
                corpus_provenance=provenance, heldout_overlap_bytes_dropped=dropped,
                corpus_sha256={split: {domain: sha256(raw).hexdigest() for domain, raw in data.items()}
                               for split, data in (("train", train), ("eval", evaluation))})


CONTROL = r"""
from itertools import count
from types import SimpleNamespace
import sys, torch
from benchmarks import gate_custody
from nexus_expanse import cli

clock = count()
cli.time = SimpleNamespace(perf_counter=lambda: float(next(clock)))
wall, cpu = count(), count()
gate_custody.time = SimpleNamespace(monotonic=lambda: float(next(wall)), process_time=lambda: float(next(cpu)))
git = cli.scaling.git
def controlled_git(*args):
    return sys.argv[1].encode() + b'\n' if args == ('rev-parse', '--verify', 'HEAD') else git(*args)
cli.scaling.git = controlled_git

if sys.argv[2] == "logits":
    torch.set_num_threads(1)
    geometry = cli.scaling.Geometry(42, 32, 32, 1, 2, 1, 1)
    model = cli.scaling.model_for(geometry, "causal_attention_skill", torch.device("cpu")).eval()
    model.load_state_dict(torch.load(sys.argv[3], weights_only=True, map_location="cpu"))
    with torch.inference_mode():
        sys.stdout.buffer.write(model.forward_neural(torch.arange(32)[None])[0].numpy().tobytes())
else:
    cli.main(sys.argv[2:])
"""


def flag_off_parity(baseline):
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        train, evaluation, snapshot, pack, ledger = (
            directory / name for name in ("train.bin", "eval.bin", "native.pt", "tasks.jsonl", "ledger.jsonl"))
        run = directory / "run"
        train.write_bytes(b"simple training bytes\n" * 8)
        evaluation.write_bytes(b"other evaluation text\n" * 8)
        pack.write_text(json.dumps(dict(suite="gsm8k", id="one", prompt="What is 2+3?",
                                        answer="The answer is: 5", max_bytes=24)) + "\n")
        comparison = []
        for root, args in ((baseline, []), (ROOT, []), (ROOT, ["--optimizer", "adamw"])):
            for path in (snapshot, ledger):
                path.unlink(missing_ok=True)
            if run.exists():
                shutil.rmtree(run)

            def call(*command):
                return subprocess.check_output([sys.executable, "-c", CONTROL, BASE, *map(str, command)], cwd=root)

            stdout = call("train", "--device", "cpu", "--train-file", train, "--eval-file", evaluation,
                          "--directory", run, "--skill-backbone", "--dim", 32, "--layers", 2, "--context", 32,
                          "--epochs", 1, "--steps-per-epoch", 2, "--batch-per-domain", 1, "--eval-blocks", 1,
                          "--snapshot-quant", "int8", "--save-snapshot", snapshot, *args)
            final = run / "gate17-final.pt"
            logits = call("logits", final)
            ladder = call("eval-ladder", "--snapshot", snapshot, "--tasks-jsonl", pack, "--ledger-jsonl", ledger,
                          "--always-wake", "--no-episodic", "--candidates", 2)
            comparison.append(dict(train_stdout=stdout, training_weights=final.read_bytes(),
                                   epoch_checkpoint=(run / "gate17-epoch-01.pt").read_bytes(), logits=logits,
                                   int8_snapshot=snapshot.read_bytes(), ladder_stdout=ladder, ledger=ledger.read_bytes()))
        return {name: dict(exact=all(item[name] == raw for item in comparison[1:]),
                           bytes=len(raw), sha256=sha256(raw).hexdigest()) for name, raw in comparison[0].items()}


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def main(baseline, pytest_log):
    source = git(ROOT, "rev-parse", "HEAD")
    if (git(baseline, "rev-parse", "HEAD") != BASE or git(ROOT, "rev-parse", "HEAD^") != ORIGINAL_FREEZE
            or git(ROOT, "rev-parse", ORIGINAL_FREEZE + "^") != BASE
            or git(baseline, "status", "--porcelain") or git(ROOT, "status", "--porcelain")):
        raise SystemExit("expected a clean frozen Phase 48 commit and clean v3.9.0 comparator")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        for seed in SEEDS:
            directory = Path(temp) / str(seed)
            directory.mkdir()
            row = score(seed, directory)
            rows.append(row)
            print(f"{seed} engineering={row['engineering']} pass={row['passed']} "
                  f"delta={row['bpb_delta']:.6f}", file=sys.stderr, flush=True)
    prefix_run = subprocess.run([sys.executable, "benchmarks/prefix_causality_dev.py"], cwd=ROOT,
                                capture_output=True, check=False)
    prefix = json.loads(prefix_run.stdout)
    off = flag_off_parity(baseline)
    print("Running bare offline pytest -q", file=sys.stderr, flush=True)
    env = os.environ | dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with pytest_log.open("wb") as log:
        suite = subprocess.run(["pytest", "-q"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    stdout = pytest_log.read_bytes()
    engineering = (all(row["engineering"] for row in rows) and prefix_run.returncode == 0 and not prefix["fails"]
                   and prefix["max_diff"] == 0.0 and prefix["seeds"] == 100 and all(a["exact"] for a in off.values())
                   and suite.returncode == 0)
    passed = sum(row["passed"] for row in rows)
    print(json.dumps(dict(schema="nexus-phase48-muon-optimizer-dev-v1", source_sha=source,
                          source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"), baseline_sha=BASE,
                          device="cpu", torch=str(torch.__version__), steps=STEPS, eval_interval=EVAL_INTERVAL,
                          seeds=rows, seeds_passed=passed, prefix=prefix, flag_off=off,
                          original_attempt=dict(source_sha=ORIGINAL_FREEZE, completed_seed=6001,
                                                bpb_delta_rounded=-0.124360, stopped_before_training_seed=6002,
                                                reason="Phase 13 held-out code shared a 32-byte training window"),
                          pytest=dict(returncode=suite.returncode, stdout_sha256=sha256(stdout).hexdigest(),
                                      summary=stdout.decode(errors="replace").splitlines()[-1]),
                          verdicts=dict(engineering="PASS" if engineering else "FAIL",
                                        scientific_gate="PASS" if engineering and passed >= 4 else "NO_GO",
                                        deployment="DEV_ONLY_PENDING_AUDIT")), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--pytest-log", type=Path, required=True)
    args = parser.parse_args()
    main(args.baseline.resolve(), args.pytest_log.resolve())
