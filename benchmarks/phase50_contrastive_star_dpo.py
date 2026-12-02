"""Frozen CPU gate for native verifier-contrastive STaR."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks import phase43_code_repair as harvest_control
from benchmarks import phase48_muon_optimizer as train_control
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.dpo import Pair, load_pairs, objective, optimize_batch, plan_epochs, response_scores
from nexus_expanse.livebench_eval import Suite, Task
from nexus_expanse.self_distill import harvest_verified_traces, write_harvest
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch, make_verifier, ungraded_candidate
from scripts.prepare_gpu_corpus import assert_disjoint, corpus_bytes, grams

BASE = "42d673ee8e49f1742caca3d78bbe8f7e5b4668a7"
SEEDS = tuple(range(6201, 6206))
CPU = torch.device("cpu")
PRETRAIN_STEPS, CANDIDATES, EPOCHS, BATCH = 480, 16, 3, 4
BETA, SFT_WEIGHT = 0.1, 0.1


def fixtures(split, count):
    tasks, pairs = [], []
    for index in range(count):
        tag = f"{split}{index:02x}"
        target = 7 + index % 2
        magnitude = (10 if split == "fit" else 30) + index
        math_prompt = f"#{tag}\n{magnitude}+(-{magnitude})+{target}=".encode()
        math_check = make_verifier("arithmetic", math_prompt)
        tasks.append(Task(f"math-{tag}", "math", math_prompt, math_check, 6, b"\n", "arithmetic"))
        pairs.append(Pair(tasks[-1].id, math_prompt, f"{target}\n".encode(), f"{15-target}\n".encode()))

        offset = 1 + index % 2
        code_prompt = f"# 2x+{offset} {tag}\ndef f(x):\n".encode()
        check_inputs = (0, 3, -2) if split == "fit" else (1, 4, -3)
        check = make_verifier("python_fn", code_prompt, [dict(args=[x], expected=2*x+offset) for x in check_inputs])
        tasks.append(Task(f"code-{tag}", "coding", code_prompt, check, 24, b"\n\n", "python_fn"))
        pairs.append(Pair(tasks[-1].id, code_prompt, f"    return x*2+{offset}\n\n".encode(),
                          f"    return x*2+{3-offset}\n\n".encode()))
    return tasks, pairs


def spans(pairs):
    return [pair.prompt + answer for pair in pairs for answer in (pair.chosen, pair.rejected)]


def corpus(seed):
    train, fit_labels = fixtures("fit", 12)
    held, held_labels = fixtures("held", 8)
    fit_anchor = corpus_bytes(seed, "train", "prose", 4096)
    held_anchor = corpus_bytes(seed, "eval", "prose", 2048)
    held_spans = {"anchor": held_anchor, **{str(i): raw for i, raw in enumerate(spans(held_labels))}}
    assert_disjoint([fit_anchor, *spans(fit_labels)], held_spans)
    return train, fit_labels, held, held_labels, fit_anchor, held_anchor, held_spans


def build_base(seed, labels, anchor):
    model = scaling.model_for(scaling.Geometry(seed, 32, 64, 1, 1, 1, 1),
                              "causal_attention_skill", CPU)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    rng = random.Random(seed)
    for step in range(PRETRAIN_STEPS):
        selected = []
        for p in rng.sample(labels, BATCH):
            selected.append(p if rng.random() >= 0.55 else Pair(p.task_id, p.prompt, p.rejected, p.chosen))
        optimizer.zero_grad(set_to_none=True)
        scores, _ = response_scores(model, selected)
        lengths = scores.new_tensor([len(p.chosen) for p in selected])
        anchor_batch, keep, _ = scaling.make_batch([(anchor, step % scaling.block_count(anchor, 32))], 32, CPU)
        language_loss = scaling.loss_for(model, anchor_batch, keep, "fp32", CPU)
        scaling.update(model, optimizer, objective(scores, None, lengths, beta=BETA, sft_weight=SFT_WEIGHT)
                       + 0.25 * language_loss)
    return scaling.build_unified(model.eval(), {scaling.STREAM: anchor}).snapshot()


def sft_arm(payload, pairs, seed):
    unified = NexusExpanseUnified.restore(payload)
    model = unified.backbone.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    steps = 0
    for plan in plan_epochs(pairs, EPOCHS, EPOCHS, seed):
        for start in range(0, len(plan), BATCH):
            batch = [pairs[i] for i in plan[start:start+BATCH]]
            optimize_batch(model, optimizer, batch, None, beta=BETA, sft_weight=SFT_WEIGHT)
            steps += 1
    return unified.snapshot(), steps


def dpo_arm(directory, base, pairs_file, seed):
    out = directory / "dpo.pt"
    command = [sys.executable, "-m", "nexus_expanse.cli", "train-dpo",
               "--init-snapshot", str(base), "--pairs-jsonl", str(pairs_file),
               "--directory", str(directory / "dpo"), "--seed", str(seed),
               "--epochs", str(EPOCHS), "--max-repeat-per-task", str(EPOCHS), "--batch-size", str(BATCH),
               "--beta", str(BETA), "--sft-weight", str(SFT_WEIGHT), "--save-snapshot", str(out)]
    stdout = subprocess.check_output(command, cwd=ROOT)
    report = json.loads(stdout.splitlines()[-1])
    return out.read_bytes(), report


@torch.inference_mode()
def held_metrics(payload, tasks, labels, anchor, *, seed):
    engine = VerifiedByteSearch(payload, always_wake=True, no_episodic=True)
    results = []
    for task, label in zip(tasks, labels, strict=True):
        result = engine.run(task.prompt, task.verify, candidates=1, max_bytes=task.max_bytes,
                            stop_bytes=task.stop, temperature=0, seed=seed)
        response = result.selected.raw
        expected_failure = b"".join(response.split()) == b"".join(label.rejected.split())
        results.append(dict(category=task.category, exact=result.selected.verification.passed,
                            failure_mode=expected_failure, donor_forward_calls=result.donor_forward_calls))
    model = NexusExpanseUnified.restore(payload).backbone
    margin = sum(float((response_scores(model, (pair,))[0][0] * torch.tensor([1, -1])).sum())
                 for pair in labels) / len(labels)
    total_loss = size = 0
    for index in range(24):
        batch, keep, valid = scaling.make_batch([(anchor, index)], 32, CPU)
        total_loss += float(scaling.loss_for(model, batch, keep, "fp32", CPU, reduction="sum"))
        size += valid
    return dict(accuracy=sum(row["exact"] for row in results)/len(results), task_count=len(results),
                exact=sum(row["exact"] for row in results), failure_mode_errors=sum(row["failure_mode"] for row in results),
                margin=margin, anchor_bpb=total_loss/(size*math.log(2)), tasks=results,
                donor_forward_calls=sum(row["donor_forward_calls"] for row in results))


def replay_int8(payload, seed):
    quant = NexusExpanseUnified.restore(payload).snapshot(snapshot_quant="int8")
    traces, proposals, calls = [], [], 0
    for _ in range(2):
        decoder = VerifiedByteSearch(quant, always_wake=True, no_episodic=True)
        traces.append(decoder.forecast_trace(b"byte replay", bytes(range(256))).view(torch.int64))
        result = decoder.run(b"byte replay", ungraded_candidate, candidates=4, max_bytes=8, seed=seed)
        proposals.append([(c.raw, c.logprob.hex()) for c in result.candidates])
        calls += result.donor_forward_calls
    return dict(exact=torch.equal(*traces) and proposals[0] == proposals[1], alphabet=traces[0].shape[-1],
                donor_forward_calls=calls, int8_sha256=sha256(quant).hexdigest())


def score(seed, directory):
    train, fit_labels, held, held_labels, fit_anchor, held_anchor, held_spans = corpus(seed)
    with forbid_donor_forward() as guard:
        payload = build_base(seed, fit_labels, fit_anchor)
        engine = VerifiedByteSearch(payload, always_wake=True, no_episodic=True)
        blocked = {gram for raw in held_spans.values() for gram in grams(raw)}
        harvest = harvest_verified_traces(engine, Suite(tuple(train), ()), candidates=CANDIDATES,
                                          temperature=0.7, top_p=1.0, seed=seed, max_pairs_per_task=2,
                                          blocked=blocked, pair_holdout_prompts={t.prompt for t in held})
        pair_path, snapshot = directory / "pairs.jsonl", directory / "base.pt"
        write_harvest(harvest, directory / "winners.bin", pairs_out=pair_path)
        snapshot.write_bytes(payload)
        types = {row["task_id"].split("-", 1)[0] for row in harvest.pairs}
        provenance = dict(pair_count=len(harvest.pairs), pair_sha256=sha256(pair_path.read_bytes()).hexdigest(),
                          domains=sorted(types), base_sha256=sha256(payload).hexdigest(),
                          fit_stream_sha256=sha256(b"".join(spans(fit_labels)) + fit_anchor).hexdigest(),
                          held_stream_sha256=sha256(b"".join(spans(held_labels)) + held_anchor).hexdigest())
        if types != {"math", "code"}:
            replay = replay_int8(payload, seed)
            calls = guard.donor_forward_calls + harvest.donor_forward_calls + replay["donor_forward_calls"]
            return dict(seed=seed, passed=False, engineering=replay["exact"] and replay["alphabet"] == 256
                        and calls == 0, donor_forward_calls=calls, replay=dict(base=replay),
                        reason="missing genuine harvested contrasts for one or more modalities", **provenance)
        pairs = load_pairs(pair_path)
        assert_disjoint(spans(pairs), held_spans)
        sft, sft_steps = sft_arm(payload, pairs, seed)
        dpo, trained = dpo_arm(directory, snapshot, pair_path, seed)
        metrics = {name: held_metrics(raw, held, held_labels, held_anchor, seed=seed)
                   for name, raw in (("base", payload), ("sft", sft), ("dpo", dpo))}
        replay = {name: replay_int8(raw, seed) for name, raw in (("sft", sft), ("dpo", dpo))}
    base, winner, contrastive = (metrics[k] for k in ("base", "sft", "dpo"))
    donor_calls = (guard.donor_forward_calls + harvest.donor_forward_calls + trained["donor_forward_calls"]
                   + sum(r["donor_forward_calls"] for r in (*metrics.values(), *replay.values())))
    anchor_drift = {k: metrics[k]["anchor_bpb"] - base["anchor_bpb"] for k in ("sft", "dpo")}
    engineering = (sft_steps == trained["steps"] and donor_calls == 0 and
                   all(r["exact"] and r["alphabet"] == 256 for r in replay.values()))
    passed = (engineering and contrastive["margin"] > max(base["margin"], winner["margin"])
              and contrastive["exact"] > winner["exact"]
              and contrastive["failure_mode_errors"] < winner["failure_mode_errors"]
              and (anchor_drift["dpo"] < anchor_drift["sft"] or anchor_drift["dpo"] <= 0.03))
    return dict(seed=seed, passed=passed, engineering=engineering, metrics=metrics, anchor_drift=anchor_drift,
                donor_forward_calls=donor_calls, replay=replay, update_steps=sft_steps, **provenance)


def main(baseline, pytest_log):
    git = train_control.git
    source = git(ROOT, "rev-parse", "HEAD")
    if (git(baseline, "rev-parse", "HEAD") != BASE or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(ROOT, "status", "--porcelain") or git(baseline, "status", "--porcelain")):
        raise SystemExit("expected clean frozen Phase 50 source and clean v3.10.0 baseline")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    with tempfile.TemporaryDirectory() as path:
        for seed in SEEDS:
            directory = Path(path) / str(seed)
            directory.mkdir()
            row = score(seed, directory)
            rows.append(row)
            print(f"{seed} engineering={row['engineering']} pass={row['passed']} pairs={row['pair_count']}",
                  file=sys.stderr, flush=True)
    prefix_run = subprocess.run([sys.executable, "benchmarks/prefix_causality_dev.py"], cwd=ROOT,
                                capture_output=True, check=False)
    prefix = json.loads(prefix_run.stdout)
    train_control.BASE = harvest_control.BASE = BASE
    off = dict(train=train_control.flag_off_parity(baseline), harvest=harvest_control.parity(baseline))
    print("Running bare offline pytest -q", file=sys.stderr, flush=True)
    env = os.environ | dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with pytest_log.open("wb") as log:
        suite = subprocess.run(["pytest", "-q"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    stdout = pytest_log.read_bytes()
    engineering = (all(row["engineering"] for row in rows) and prefix_run.returncode == 0 and not prefix["fails"]
                   and prefix["max_diff"] == 0.0 and prefix["seeds"] == 100
                   and all(a["exact"] for comparison in off.values() for a in comparison.values())
                   and suite.returncode == 0)
    passed = sum(row["passed"] for row in rows)
    print(json.dumps(dict(schema="nexus-phase50-contrastive-star-dpo-dev-v1", source_sha=source,
                          source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"), baseline_sha=BASE,
                          device="cpu", torch=str(torch.__version__), seeds=rows, seeds_passed=passed,
                          prefix=prefix, flag_off=off,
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
