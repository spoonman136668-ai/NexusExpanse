"""Frozen offline CPU qualification of VICReg training."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import mean
import sys
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate17_gpu_scaling_harness import git
from benchmarks.gate_custody import peak_rss
from benchmarks.phase13_warmstart_train import cli
from benchmarks.phase23_snapshot_finetune import exact_snapshot
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.vicreg import forward_with_pre_norm

BASE = "f88539bca8d464c74ef841f0c03b4335724c0eca"
PREREG = "docs/PHASE29_VICREG_AND_SCALED_ASSIMILATE_PREREG.md"
SEEDS = tuple(range(4001, 4006))
FIT_SOURCES = ("docs/RESEARCH.md", "nexus_expanse/memory.py")
CHECK_SOURCES = ("docs/ARCHITECTURE_V1.md", "nexus_expanse/verified_search.py")
CONTEXT = 64
BASELINE = 0.0
TREATMENT = 0.05


def byte_windows(raw, size):
    return (raw[i:i + size] for i in range(len(raw) - size + 1))


def corpus():
    fit = b"".join(git("show", f"{BASE}:{source}")[:8193] for source in FIT_SOURCES)
    fit_windows = set(byte_windows(fit, 32))
    check = bytearray()
    records = []
    for source in CHECK_SOURCES:
        raw = git("show", f"{BASE}:{source}")
        count = 0
        stride = CONTEXT + 1
        for start in range(0, len(raw) - CONTEXT, stride):
            record = raw[start:start + stride]
            if not fit_windows.isdisjoint(byte_windows(bytes(check[-31:]) + record, 32)):
                continue
            check.extend(record)
            records.append(record)
            count += 1
            if count == 32:
                break
        if count != 32:
            raise ValueError(f"insufficient disjoint CHECK records in {source}")
    return fit, bytes(check), records


def train(root, sources, seed, weight, *, resume=False, accum=1, quant="fp32"):
    output = root / "snapshot.pt"
    directory = root / "train"
    fit, check = sources
    args = ("train", "--train-file", fit, "--eval-file", check, "--directory", directory,
            "--device", "cpu", "--dtype", "fp32", "--seed", seed, "--dim", 32,
            "--context", CONTEXT, "--epochs", 2, "--steps-per-epoch", 32,
            "--batch-per-domain", 4, "--eval-blocks", 32, "--epoch-limit", 1 if resume else 2,
            "--grad-accum", accum, "--skill-backbone", "--use-sdpa", "--vicreg-weight", weight)
    if resume:
        cli(*args)
    export = cli(*args, "--save-snapshot", output, "--snapshot-quant", quant)
    receipt = json.loads((directory / "gate17.json").read_bytes())
    if digest(output) != export["snapshot_sha256"]:
        raise ValueError("snapshot checksum mismatch")
    expected_config = dict(weight=weight, var_weight=1.0, cov_weight=0.04) if weight else None
    if receipt["identity"].get("vicreg") != expected_config:
        raise ValueError("run identity did not bind the objective")
    return output, dict(export=export, receipt=receipt)


def donor_calls(run):
    return run["export"]["donor_forward_calls"] + run["receipt"]["fresh_evaluation"]["donor_forward_calls"]


@torch.inference_mode()
def greedy_ratio(archive, records):
    model = NexusExpanseUnified.restore(archive, fast_decode=True)
    model.no_episodic = True
    model.reader.minimum_probability = 2.0
    ratios = []
    for i in (0, 16, 32, 48):
        model.reset_context()
        forecast = model.prefill(records[i][:32], adapt=False)
        continuation = bytearray()
        for index in range(128):
            byte = int(forecast.mixed.argmax())
            continuation.append(byte)
            if index + 1 < 128:
                forecast = model.step(byte, adapt=False)
        grams = set(byte_windows(bytes(continuation), 8))
        ratios.append(len(grams) / (128 - 8 + 1))
    return dict(mean=mean(ratios), prompts=ratios)


@torch.inference_mode()
def measure(archive, records):
    model = NexusExpanseUnified.restore(archive)
    tokens = torch.tensor([list(record) for record in records], dtype=torch.long)
    outputs, hidden = forward_with_pre_norm(model.backbone, tokens[:, :-1])
    targets = tokens[:, 1:, None]
    bp = -outputs[0].double().log_softmax(-1).gather(-1, targets).mean().item() / math.log(2)
    features = hidden.flatten(0, 1).double()
    centered = features - features.mean(0)
    covariance = (centered.T @ centered) / (len(centered) - 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min_(0)
    positive = eigenvalues[eigenvalues > 0]
    probabilities = positive / positive.sum()
    rank = math.exp(float(-(probabilities * probabilities.log()).sum())) if len(positive) else 0.0
    return dict(bpb=bp, effective_rank=rank, dead_channels=int((covariance.diag().sqrt() < 0.1).sum()),
                unique_8gram_ratio=greedy_ratio(archive, records))


@torch.inference_mode()
def prefix_probe(archive, seed):
    model = NexusExpanseUnified.restore(archive)
    failures = []
    maximum = 0.0
    for idx in range(20):
        probe_seed = seed * 100 + idx
        rng = torch.Generator().manual_seed(probe_seed)
        shared = torch.randint(256, (1, 32), generator=rng)
        full = torch.cat((shared.expand(2, -1), torch.randint(256, (2, 32), generator=rng)), dim=1)
        a, b = (model.forward_neural(row[None])[0][0, :32] for row in full)
        c = model.forward_neural(shared)[0][0]
        delta = max((a - b).abs().max().item(), (a - c).abs().max().item())
        maximum = max(maximum, delta)
        if delta:
            failures.append(probe_seed)
    return dict(probes=20, failures=failures, max_diff=maximum)


def verdict(rows):
    baseline, treated = ([row[name] for row in rows] for name in ("baseline", "vicreg"))
    rank_wins = sum(b["effective_rank"] > a["effective_rank"] for a, b in zip(baseline, treated, strict=True))
    bpb_delta = mean(b["bpb"] - a["bpb"] for a, b in zip(baseline, treated, strict=True))
    repetition_delta = mean(b["unique_8gram_ratio"]["mean"] - a["unique_8gram_ratio"]["mean"]
                            for a, b in zip(baseline, treated, strict=True))
    checks = dict(rank=rank_wins >= 4, bpb=bpb_delta <= 0.05, repetition=repetition_delta >= 0.0)
    return dict(status="PASS" if all(checks.values()) else "FAIL", checks=checks,
                effective_rank_wins=rank_wins, mean_bpb_delta=bpb_delta, mean_unique_8gram_delta=repetition_delta,
                mean_dead_channel_delta=mean(b["dead_channels"] - a["dead_channels"]
                                              for a, b in zip(baseline, treated, strict=True)))


def run(root):
    fit, check, records = corpus()
    inputs = root / "fit.bin", root / "check.bin"
    inputs[0].write_bytes(fit)
    inputs[1].write_bytes(check)
    source_info = dict(fit_sha256=digest(inputs[0]), check_sha256=digest(inputs[1]),
                       fit_bytes=len(fit), check_bytes=len(check), check_records=len(records), shared_32_byte_windows=0)
    rows, calls = [], 0
    exact_runs = True
    for seed in SEEDS:
        archives = {}
        scores = {}
        runs = {}
        for name, weight in (("baseline", BASELINE), ("vicreg", TREATMENT)):
            archive, receipt = train(root / f"{seed}-{name}", inputs, seed, weight)
            archives[name] = archive.read_bytes()
            calls += donor_calls(receipt)
            scores[name] = measure(archives[name], records)
            runs[name] = receipt
            exact_runs &= (receipt["receipt"]["cold_equal"] and receipt["export"]["exact_state"]
                           and receipt["export"]["round_trip_probabilities"] == 0.0
                           and not any(receipt["export"]["parity"].values()))
        if runs["baseline"]["receipt"]["initial_hash"] != runs["vicreg"]["receipt"]["initial_hash"]:
            raise ValueError("the paired models did not share their initial state")
        prefix = prefix_probe(archives["vicreg"], seed)
        rows.append(dict(seed=seed, **scores, prefix=prefix,
                         arms={name: dict(initial_hash=arm["receipt"]["initial_hash"],
                                          final_hash=arm["receipt"]["final_hash"],
                                          checkpoint_sha256=arm["receipt"]["checkpoint_sha256"],
                                          snapshot_sha256=arm["export"]["snapshot_sha256"],
                                          cold_equal=arm["receipt"]["cold_equal"]) for name, arm in runs.items()}))
        print(f"Scored Phase 29 seed {seed}", flush=True)
    direct_path, direct = train(root / "resume-direct", inputs, SEEDS[0], TREATMENT, accum=2, quant="int8")
    resume_path, resumed = train(root / "resume-sliced", inputs, SEEDS[0], TREATMENT, resume=True, accum=2, quant="int8")
    calls += donor_calls(direct) + donor_calls(resumed)
    first, second = direct["receipt"], resumed["receipt"]
    distinct_workers = len({r["telemetry"]["worker_pid"] for r in second["epochs"]}) == 2
    exact_resume = (
        distinct_workers and direct_path.read_bytes() == resume_path.read_bytes()
        and first["final_hash"] == second["final_hash"]
        and [r["sha256"] for r in first["epochs"]] == [r["sha256"] for r in second["epochs"]]
        and all(r["receipt"]["cold_equal"] and exact_snapshot(r["export"]) for r in (direct, resumed))
    )
    return dict(corpus=source_info, seeds=rows, all_arm_roundtrips_exact=bool(exact_runs),
                exact_resume=exact_resume, resume=dict(direct=direct, resumed=resumed),
                prefix=dict(probes=sum(r["prefix"]["probes"] for r in rows),
                            max_diff=max(r["prefix"]["max_diff"] for r in rows),
                            failures=[seed for r in rows for seed in r["prefix"]["failures"]]),
                donor_forward_calls=calls, scientific=verdict(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    intent = out.with_suffix(".intent.json")
    head = git("rev-parse", "HEAD").decode().strip()
    if (out.is_relative_to(ROOT) or out.exists() or intent.exists() or git("status", "--porcelain")
            or git("rev-parse", "HEAD^").decode().strip() != BASE or not git("ls-tree", head, PREREG)):
        parser.error("run the clean Phase 29 preregistration commit with a fresh external output")
    source = dict(base=BASE, source_commit=head, source_tree=git("rev-parse", "HEAD^{tree}").decode().strip(),
                  prereg_sha256=digest(ROOT / PREREG))
    atomic(intent, source)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    with forbid_donor_forward() as guard, tempfile.TemporaryDirectory(prefix="phase29-vicreg-") as tmp:
        evidence = run(Path(tmp))
    evidence["donor_forward_calls"] += guard.donor_forward_calls
    qualified = (evidence["exact_resume"] and evidence["all_arm_roundtrips_exact"]
                 and evidence["prefix"]["probes"] == 100 and evidence["prefix"]["max_diff"] == 0.0
                 and evidence["donor_forward_calls"] == 0)
    if git("rev-parse", "HEAD").decode().strip() != head or git("status", "--porcelain"):
        parser.error("the scored source changed")
    result = dict(schema="nexus.phase29-vicreg-dev.v1", **source, offline=True,
                  platform=platform.platform(), torch=str(torch.__version__),
                  wall_seconds=time.perf_counter() - started, peak_rss_bytes=peak_rss(),
                  engineering="PASS" if qualified else "FAIL", **evidence)
    atomic(out, result)
    print(json.dumps(dict(engineering=result["engineering"], scientific=result["scientific"],
                          donor_forward_calls=result["donor_forward_calls"])))
    if not qualified:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
