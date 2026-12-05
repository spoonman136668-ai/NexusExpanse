"""Frozen five-seed CPU development gate for GRPO and Cautious AdamW."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
from statistics import mean
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from benchmarks.dev_artifacts import atomic, atomic_bytes, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase65_boundary_compute_gate import batches, cli_parity, init, measure, step, training_parity
from benchmarks.phase65_corpus import build, windows
from benchmarks.phase69_entropy_boundary_branch_gate import boundary_flag_off, branch_prefix, tiny_model
from benchmarks.phase72_grpo_fixture import anchor, jsonl, records
from benchmarks.prefix_causality_dev import run, run_boundary, run_boundary_snapshots
from nexus_expanse.cautious_adamw import CautiousAdamW
from nexus_expanse.cli import default_model
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.grpo import DOMAINS, categorical_kl, check_mix, parse_tasks, trace
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified

BASE = "a0f2fb221235f51120e4c9f916ca4747a41f2d47"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE72_GRPO_AND_CADAMW_PREREG.md"
MANIFEST = ROOT / "docs/PHASE65_CORPUS_MANIFEST.json"
FIXTURE = ROOT / "benchmarks/phase72_grpo_fixture.py"
SEEDS = range(8401, 8406)
WARM_START_STEPS = 12
GRPO_STEPS = 24
GRPO_LR = 0.0001
KL_BUDGET = 0.10
ANCHOR_BUDGET = 0.05
CLI = [sys.executable, "-m", "nexus_expanse.cli"]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def datasets():
    fit, check, manifest = build()
    if manifest != json.loads(MANIFEST.read_bytes()):
        raise ValueError("raw-byte corpus differs from Phase 65 manifest")
    raw_streams = [windows(raw) for group in (fit, check) for raw in group.values()]
    excluded = set().union(*raw_streams)
    anchor_bytes = anchor(excluded)
    fit_records, eval_records = tuple(records(False)), tuple(records(True))
    fit_tasks, eval_tasks = parse_tasks(jsonl(fit_records)), parse_tasks(jsonl(eval_records))
    id_overlap = {t.id for t in fit_tasks} & {t.id for t in eval_tasks}
    prompt_overlap = {t.context for t in fit_tasks} & {t.context for t in eval_tasks}
    prompt_windows = [set().union(*(windows(t.context) for t in tasks)) for tasks in (fit_tasks, eval_tasks)]
    corpus_overlap = sum(len(a & b) for i, a in enumerate(raw_streams) for b in raw_streams[i + 1:])
    anchor_overlap = len(windows(anchor_bytes) & excluded)
    task_overlap = len(prompt_windows[0] & prompt_windows[1])
    cross_fixture_overlap = len((prompt_windows[0] | prompt_windows[1]) & (excluded | windows(anchor_bytes)))
    warm_data = [task.context + answer.encode() for task, (_, answer) in zip(fit_tasks, fit_records, strict=True)]
    warm_windows = set().union(*(windows(raw) for raw in warm_data))
    warm_overlap = len(warm_windows & (prompt_windows[1] | excluded | windows(anchor_bytes)))
    if any((id_overlap, prompt_overlap, corpus_overlap, anchor_overlap, task_overlap,
            cross_fixture_overlap, warm_overlap)):
        raise ValueError("Phase 72 fixtures overlap")
    math_warm = sum(len(raw) for raw, task in zip(warm_data, fit_tasks, strict=True) if task.domain == "math")
    if 100 * math_warm > 15 * sum(map(len, warm_data)):
        raise ValueError("warm-start corpus exceeds the math-byte cap")
    details = dict(raw_corpus=manifest, pairwise_corpus_shared_windows=corpus_overlap,
                   anchor=dict(bytes=len(anchor_bytes), sha256=sha(anchor_bytes), shared_windows=anchor_overlap),
                   warm_start=dict(sha256=[sha(raw) for raw in warm_data], math_bytes=math_warm,
                                   total_bytes=sum(map(len, warm_data)), shared_32_byte_windows=warm_overlap),
                   task_sets=dict(train_sha256=sha(jsonl(fit_records)), eval_sha256=sha(jsonl(eval_records)),
                                  train=check_mix(fit_tasks), eval=check_mix(eval_tasks),
                                  shared_ids=len(id_overlap), shared_prompts=len(prompt_overlap),
                                  shared_32_byte_windows=task_overlap,
                                  cross_fixture_shared_32_byte_windows=cross_fixture_overlap))
    return fit, check, anchor_bytes, fit_records, fit_tasks, eval_tasks, warm_data, details


def pretrain(seed, cautious, fit_batches):
    model = init(seed, True)
    optimizer_class = CautiousAdamW if cautious else torch.optim.AdamW
    optimizer = optimizer_class(model.parameters(), lr=0.003, weight_decay=0.01)
    times = []
    for batch in fit_batches:
        start = time.perf_counter_ns()
        step(model, optimizer, batch)
        times.append(time.perf_counter_ns() - start)
    state_bytes = {}
    for state in optimizer.state.values():
        for name, value in state.items():
            state_bytes[name] = state_bytes.get(name, 0) + value.nbytes
    return model, dict(step_times_ns=times, mean_step_ns=mean(times), state_tensor_bytes=state_bytes,
                       state_total_bytes=sum(state_bytes.values()))


def warm_start(model, tasks, warm_data):
    active = torch.nn.utils.rnn.pad_sequence([torch.tensor(list(raw)) for raw in warm_data], batch_first=True)
    columns = torch.arange(active.shape[1] - 1)[None]
    answer_start = torch.tensor([len(task.context) - 1 for task in tasks])[:, None]
    answer_end = torch.tensor([len(raw) - 1 for raw in warm_data])[:, None]
    keep = (columns >= answer_start) & (columns < answer_end)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    model.train()
    for _ in range(WARM_START_STEPS):
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_neural(active[:, :-1])[0]
        F.cross_entropy(logits[keep], active[:, 1:][keep]).backward()
        optimizer.step()
    return export(model)


def export(model):
    return snapshot_checks(NexusExpanseUnified(model, default_model().reader.counts), snapshot_quant="int8")[0]


def cli(*args):
    return json.loads(subprocess.check_output([*CLI, *map(str, args)], cwd=ROOT))


@torch.inference_mode()
def replay(path):
    verified = cli("verify", "--snapshot", path, "--snapshot-sha256", digest(path))
    raw = path.read_bytes()
    reference = NexusExpanseUnified.restore(raw)
    span = bytes(range(256)) + "raw UTF-8 é".encode()
    full = reference.forward_neural(torch.tensor([list(span)]))[0][0]
    maximum, exact = 0.0, True
    for fast in (False, True):
        model = NexusExpanseUnified.restore(raw, fast_kv_cache=fast)
        exact &= model.snapshot(snapshot_quant="int8") == raw
        for logits, byte in zip(full, span, strict=True):
            maximum = max(maximum, float((logits - model.stream.append(byte)).abs().max()))
        model.reset_context()
        forecast = model.prefill(span, adapt=False)
        exact &= torch.equal(forecast.patch, full[-1].double().softmax(0))
        cursor = model.snapshot(snapshot_quant="int8")
        restored = NexusExpanseUnified.restore(cursor, fast_kv_cache=not fast)
        exact &= restored.snapshot(snapshot_quant="int8") == cursor
        for byte in b"resume\x00\xff":
            exact &= torch.equal(model.step(byte, adapt=False).mixed, restored.step(byte, adapt=False).mixed)
    return dict(verify=verified, cached_max_diff=maximum, prefill_repack_cursor_exact=exact,
                passed=maximum == 0 and exact and verified["exact_state"] and verified["donor_forward_calls"] == 0)


def heldout(base, tuned, tasks):
    rows, kl_values = [], []
    for task in tasks:
        before, base_scores = trace(base, task)
        after, _ = trace(tuned, task)
        _, post_scores = trace(tuned, task, forced=before)
        kl_values.extend(categorical_kl(post_scores, base_scores).tolist())
        rows.append(dict(id=task.id, domain=task.domain, base=task.reward(before), grpo=task.reward(after),
                         base_hex=before.hex(), grpo_hex=after.hex()))
    rates = {metric: dict(aggregate=mean(row[metric] for row in rows),
                          **{domain: mean(row[metric] for row in rows if row["domain"] == domain)
                             for domain in DOMAINS})
             for metric in ("base", "grpo")}
    return dict(tasks=rows, pass_at_1=rates, kl_nats=max(0.0, mean(kl_values)),
                nonfinite=sum(not math.isfinite(item) for item in kl_values))


def score_grpo(seed, base_path, task_path, output, tasks, anchor_bytes):
    report = subprocess.run([*CLI, "train-grpo", "--snapshot", str(base_path), "--tasks-jsonl", str(task_path),
                             "--out-snapshot", str(output), "--steps", str(GRPO_STEPS), "--lr", str(GRPO_LR),
                             "--seed", str(seed)], cwd=ROOT, capture_output=True, text=True)
    if report.returncode:
        return dict(passed=False, exit_code=report.returncode, error=report.stderr[-2000:])
    training = json.loads(report.stdout)
    training.pop("saved_snapshot")
    base, tuned = (NexusExpanseUnified.restore(path.read_bytes()).backbone for path in (base_path, output))
    evaluation = heldout(base, tuned, tasks)
    anchor_rows = {name: measure(model, {"prose": anchor_bytes})["aggregate"]
                   for name, model in (("base", base), ("grpo", tuned))}
    anchor_rows["delta"] = anchor_rows["grpo"] - anchor_rows["base"]
    max_group_kl = max(row.get("kl_nats", 0.0) for row in training["groups"])
    criteria = dict(pass_rate_lift=evaluation["pass_at_1"]["grpo"]["aggregate"] >
                    evaluation["pass_at_1"]["base"]["aggregate"],
                    finite=evaluation["nonfinite"] == 0, kl_bounded=max_group_kl <= KL_BUDGET and
                    evaluation["kl_nats"] <= KL_BUDGET, anchor_drift=anchor_rows["delta"] <= ANCHOR_BUDGET)
    return dict(training=training, evaluation=evaluation, anchor=anchor_rows, max_group_kl_nats=max_group_kl,
                criteria=criteria, passed=all(criteria.values()))


def score_seed(seed, arms, check, anchor_bytes, fit_tasks, eval_tasks, warm_data, directory, task_path):
    reports, snapshots = {}, {}
    for name, (model, timing) in arms.items():
        bpb = measure(model, check)
        path = directory / f"{name}.pt"
        # Exporting freezes the passed model. Warm-start the Adam control below
        # from a separate mutable copy using the same learned state.
        if name == "adamw":
            warm_model = init(seed, True)
            warm_model.load_state_dict(model.state_dict())
        atomic_bytes(path, export(model))
        reports[name] = dict(timing, bpb=bpb)
        snapshots[name] = path

    adamw, cautious = reports["adamw"], reports["cautious"]
    ratio = cautious["mean_step_ns"] / adamw["mean_step_ns"]
    protected = {name: cautious["bpb"]["domains"][name] - adamw["bpb"]["domains"][name]
                 for name in ("prose", "code", "instruction")}
    criteria = dict(bpb=cautious["bpb"]["aggregate"] <= adamw["bpb"]["aggregate"],
                    protected=all(delta <= 0 for delta in protected.values()), speed=ratio <= 1.05,
                    state=cautious["state_tensor_bytes"] == adamw["state_tensor_bytes"])
    optimizer = dict(arms=reports, step_ratio=ratio, protected_bpb_deltas=protected,
                     extra_state_tensor_bytes=cautious["state_total_bytes"] - adamw["state_total_bytes"],
                     criteria=criteria, passed=all(criteria.values()))

    base, tuned = (directory / f"{name}.pt" for name in ("grpo-base", "grpo"))
    atomic_bytes(base, warm_start(warm_model, fit_tasks, warm_data))
    grpo = score_grpo(seed, base, task_path, tuned, eval_tasks, anchor_bytes)
    snapshots["grpo_base"] = base
    if tuned.exists():
        snapshots["grpo"] = tuned
    replay_rows = {name: replay(path) for name, path in snapshots.items()}
    return dict(seed=seed, optimizer=optimizer, grpo=grpo, replay=replay_rows), snapshots


def flag_off(parent, release, directory):
    result = {}
    for scope, checkout in (("phase69", parent), ("v3.15.0", release)):
        work = directory / scope
        work.mkdir()
        result[scope] = cli_parity(work, checkout, os.environ.copy())
        result[scope].update(training_parity(work, checkout))
    boundary_raw = tiny_model(True, scripted=False).snapshot(snapshot_quant="int8")
    result["phase69"].update(boundary_flag_off(boundary_raw, directory, parent))
    code = """import sys
from pathlib import Path
from benchmarks.phase69_entropy_boundary_branch_gate import tiny_model
Path(sys.argv[1]).write_bytes(tiny_model(True, scripted=False).snapshot(snapshot_quant="int8"))
"""
    baseline = directory / "parent-boundary.pt"
    subprocess.run([sys.executable, "-c", code, str(baseline)], cwd=parent, check=True)
    result["phase69"]["boundary_int8_snapshot"] = baseline.read_bytes() == boundary_raw
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "release"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    out, parent, release = (path.resolve() for path in (args.out, args.parent, args.release))
    artifacts = out.with_suffix(".artifacts")
    intent, test_log = out.with_suffix(".intent.json"), out.with_suffix(".pytest.log")
    if (git(ROOT, "rev-parse", "HEAD^") != BASE or git(parent, "rev-parse", "HEAD") != BASE
            or git(release, "rev-parse", "HEAD") != RELEASE
            or any(git(repo, "status", "--porcelain") for repo in (ROOT, parent, release))
            or out.is_relative_to(ROOT) or any(path.exists() for path in (out, artifacts, intent, test_log))
            or os.environ.get("PYTHONHASHSEED") != "0"):
        parser.error("use clean frozen checkouts, PYTHONHASHSEED=0 and a new external receipt")
    fit, check, anchor_bytes, fit_records, fit_tasks, eval_tasks, warm_data, manifest = datasets()
    binding = dict(frozen_commit=git(ROOT, "rev-parse", "HEAD"), frozen_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   phase69_commit=BASE, release_commit=RELEASE, prereg_sha256=digest(PROTOCOL),
                   runner_sha256=digest(Path(__file__)), fixture_sha256=digest(FIXTURE), fixtures=manifest)
    atomic(intent, binding)
    artifacts.mkdir()
    task_path = artifacts / "train.jsonl"
    atomic_bytes(task_path, jsonl(fit_records))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with forbid_donor_forward() as guard:
        models, rows, exports = {}, [], []
        for seed in SEEDS:
            batches_for_seed = batches(seed, fit)
            order = (False, True) if seed % 2 else (True, False)
            for cautious in order:
                pretrain(seed, cautious, batches_for_seed[:2])
            models[seed] = {"cautious" if cautious else "adamw": pretrain(seed, cautious, batches_for_seed)
                            for cautious in order}
            a, b = (models[seed][name][1]["mean_step_ns"] for name in ("adamw", "cautious"))
            print(json.dumps(dict(seed=seed, cautious_step_ratio=b / a)), flush=True)
        # Nothing below enters the optimizer timing window.
        with test_log.open("xb") as log, subprocess.Popen(
            ["pytest", "-q"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
        ) as suite:
            for seed, arms in models.items():
                directory = artifacts / str(seed)
                directory.mkdir()
                row, snapshots = score_seed(seed, arms, check, anchor_bytes, fit_tasks, eval_tasks,
                                            warm_data, directory, task_path)
                rows.append(row)
                exports.append(snapshots)
                print(json.dumps(dict(seed=seed, optimizer=row["optimizer"]["passed"], grpo=row["grpo"]["passed"],
                                      grpo_criteria=row["grpo"].get("criteria"), error=row["grpo"].get("error"))),
                      flush=True)

            prefix = dict(legacy=run(), boundary=run_boundary(), entropy_branching=branch_prefix())
            for name in ("adamw", "cautious", "grpo_base", "grpo"):
                samples = [entry[name].read_bytes() for entry in exports if name in entry]
                prefix[name] = run_boundary_snapshots(samples) if samples else dict(seeds=0, fails=["missing exports"])
            with tempfile.TemporaryDirectory(prefix="phase72-parity-") as temporary:
                parity = flag_off(parent, release, Path(temporary))
            exit_code = suite.wait()
    summary = test_log.read_text().strip().splitlines()[-1]
    tests = dict(command="pytest -q", exit_code=exit_code, summary=summary, log_sha256=digest(test_log),
                 passed=exit_code == 0 and bool(re.fullmatch(r"\d+ passed in .+", summary)))
    print(summary, flush=True)
    engineering = (tests["passed"] and guard.donor_forward_calls == 0
                   and all(p["seeds"] == 100 and not p["fails"] and p["max_diff"] == 0 for p in prefix.values())
                   and all(all(group.values()) for group in parity.values())
                   and all(len(row["replay"]) == 4 and all(r["passed"] for r in row["replay"].values())
                           for row in rows))
    totals = dict(grpo_pass_seeds=sum(row["grpo"]["passed"] for row in rows),
                  cautious_pass_seeds=sum(row["optimizer"]["passed"] for row in rows),
                  cautious_bpb_seeds=sum(row["optimizer"]["criteria"]["bpb"] for row in rows),
                  cautious_speed_seeds=sum(row["optimizer"]["criteria"]["speed"] for row in rows),
                  cautious_mean_step_ratio=mean(row["optimizer"]["step_ratio"] for row in rows),
                  extra_optimizer_state_bytes=max(row["optimizer"]["extra_state_tensor_bytes"] for row in rows))
    grpo_results = [row["grpo"] for row in rows if "evaluation" in row["grpo"]]
    if grpo_results:
        totals.update(mean_grpo_bpb_drift=mean(row["anchor"]["delta"] for row in grpo_results),
                      mean_grpo_pass_at_1={arm: {domain: mean(row["evaluation"]["pass_at_1"][arm][domain]
                                      for row in grpo_results) for domain in ("aggregate", *DOMAINS)}
                                       for arm in ("base", "grpo")})
    scientific = totals["grpo_pass_seeds"] >= 4 and totals["cautious_pass_seeds"] >= 4
    atomic(out, dict(schema="nexus-phase72-grpo-and-cadamw-dev-v1", **binding,
                     runtime=dict(device="cpu", torch=str(torch.__version__), python=platform.python_version(), threads=1,
                                  optimizer_cuda_vram_measured=False), rows=rows, summary=totals, prefix=prefix,
                     flag_off=parity, pytest=tests, donor_forward_calls=guard.donor_forward_calls,
                     engineering="PASS" if engineering else "FAIL", scientific="PASS" if scientific else "FAIL",
                     gate="PASS" if engineering and scientific else "FAIL"))


if __name__ == "__main__":
    main()
