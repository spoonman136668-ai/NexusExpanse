"""Run the frozen five-seed Phase 31 offline CPU protocol."""

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import math
from pathlib import Path
import platform
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate17_gpu_scaling_harness import git
from nexus_expanse import cli
from nexus_expanse.concept_sae import collect_residuals
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.patching import CompactBigram
from nexus_expanse.unified import NexusExpanseUnified

BASE = "ee27cc887a8d2e9763eb298cd809d0d83ebe4c51"
INITIAL_FREEZE = "7d653f6945add2a18b92211145a11177e089aadc"
PREREG = ROOT / "docs/PHASE31_MECHANISTIC_INTERPRETABILITY_PREREG.md"
SEEDS = range(4201, 4206)
WINDOW = 32


def run_cli(*args):
    stream = io.StringIO()
    with redirect_stdout(stream):
        cli.main(list(map(str, args)))
    return json.loads(stream.getvalue())


def model_for(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return NexusExpanseByteCore(n_layers=2, dim=32, n_heads=4, ffn_mult=2, dropout=0.0,
                                    enable_skip=False, max_seq_len=WINDOW, ffn_kind="dense",
                                    untied_readout=True)


def unified(backbone):
    return NexusExpanseUnified(backbone, CompactBigram.from_dense(np.zeros((256, 256), dtype="<u4")))


def train(backbone, raw):
    backbone.train()
    opt = torch.optim.AdamW(backbone.parameters(), lr=0.003, foreach=False)
    for step in range(16):
        offset = step * WINDOW
        token = torch.tensor([list(raw[offset:offset + WINDOW + 1])])
        logits = backbone.forward_neural(token[:, :-1])[0]
        loss = F.cross_entropy(logits.flatten(0, 1), token[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()


def prefix_probe(raw, seed):
    model = NexusExpanseUnified.restore(raw, fast_decode=True)
    layers = range(len(model.backbone.layers))
    failures, delta = [], 0.0
    for case in range(20):
        rng = random.Random(seed * 100 + case)
        prefix = rng.randbytes(11)
        a, b, isolated = (collect_residuals(model, text, layers, WINDOW) for text in
                          (prefix + rng.randbytes(13), prefix + rng.randbytes(13), prefix))
        gap = max(float((trace[layer][:len(prefix)] - isolated[layer]).abs().max())
                  for trace in (a, b) for layer in layers)
        delta = max(delta, gap)
        if gap != 0.0:
            failures.append(case)
    return dict(seeds=20, max_diff=delta, failures=failures)


def seed_run(directory, seed):
    directory.mkdir()
    before, after, int8, fit, check, sae = [directory / file for file in (
        "before.pt", "after.pt", "model-int8.pt", "fit.bin", "check.bin", "dictionary.sae.pt")]
    rng = random.Random(seed)
    fit.write_bytes(rng.randbytes(2048))
    check.write_bytes(rng.randbytes(1024))
    backbone = model_for(seed)
    original = unified(deepcopy(backbone))
    before.write_bytes(original.snapshot())
    raw, parity = cli.snapshot_checks(original, snapshot_quant="int8")
    int8.write_bytes(raw)
    train(backbone, fit.read_bytes())
    after.write_bytes(unified(backbone).snapshot())
    fit_report = run_cli("fit-sae", "--snapshot", int8, "--corpus", fit, "--out", sae,
                         "--features", 24, "--top-k", 4, "--steps", 300, "--seed", seed, "--window", WINDOW)
    inspect = run_cli("inspect-concepts", "--snapshot", int8, "--corpus", check, "--sae", sae,
                      "--sae-sha256", fit_report["artifact_sha256"], "--top-spans", 1)
    prompt = check.read_bytes()[:24]
    trace = run_cli("trace-decision", "--snapshot", int8, "--prompt-hex", prompt.hex(),
                    "--sae", sae, "--seed", seed, "--always-wake", "--no-episodic")
    native = NexusExpanseUnified.restore(raw, fast_decode=True)
    native.reader.minimum_probability = 2.0
    native.no_episodic = True
    prob = native.prefill(prompt, adapt=False).mixed
    same = run_cli("diff-snapshots", "--before", before, "--after", before, "--eval-file", check, "--window", WINDOW)
    trained = run_cli("diff-snapshots", "--before", before, "--after", after, "--eval-file", check, "--window", WINDOW)
    same_representations = {key: group["linear_cka"] for key, group in same["groups"].items() if "linear_cka" in group}
    trained_representations = {key: {field: group[field] for field in
                                    ("frobenius", "top_singular_value", "effective_rank_shift", "linear_cka")}
                               for key, group in trained["groups"].items() if "linear_cka" in group}
    ablation = trace["ablation"]
    top, control = ablation["top"]["neural_logit_delta"], ablation["control"]["neural_logit_delta"]
    prefix = prefix_probe(raw, seed)
    calls = sum(report["donor_forward_calls"] for report in (fit_report, inspect, trace, same, trained))
    gates = dict(
        sparse=(inspect["min_active"] == inspect["max_active"] == 4
                and inspect["reconstruction_mse"] < inspect["mean_baseline_mse"]
                and inspect["dead_latents"] / inspect["latent_count"] <= 0.05),
        attribution_win=ablation["space"] == "sae_feature" and abs(top) > abs(control),
        probe_exact=(trace["target_byte"] == int(prob.argmax())
                     and trace["target_probability"] == float(prob[trace["target_byte"]])
                     and abs(trace["neural_dla_error"]) <= 1e-5),
        drift=(same["total_weight_frobenius"] == same["peak_weight_singular_value"] == 0.0
               and all(x == 1.0 for x in same_representations.values())
               and trained["total_weight_frobenius"] > 0.0
               and all(math.isfinite(g["linear_cka"]) for g in trained_representations.values())),
        exact_int8=(parity["exact_state"] and parity["round_trip_probabilities"] == 0.0
                    and all(value == 0.0 for value in parity["parity"].values())),
        exact_prefix=prefix["max_diff"] == 0.0,
        zero_donor_forward=calls == 0,
    )
    return dict(seed=seed, gate_checks=gates, snapshot_sha256=digest(int8), fit_corpus_sha256=digest(fit),
                check_corpus_sha256=digest(check), sae_sha256=digest(sae),
                sae={key: inspect[key] for key in ("reconstruction_mse", "mean_baseline_mse", "rows",
                                                   "dead_latents", "latent_count", "min_active", "max_active")},
                trace=dict(target_byte=trace["target_byte"], neural_dla_error=trace["neural_dla_error"],
                           sae_dla=trace["sae_dla"], **ablation),
                identical=dict(frobenius=same["total_weight_frobenius"], cka=same_representations),
                trained=dict(frobenius=trained["total_weight_frobenius"], layers=trained_representations),
                exact_int8=parity, prefix=prefix, donor_forward_calls=calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    intent = out.with_suffix(".intent.json")
    head = git("rev-parse", "HEAD").decode().strip()
    if (out.is_relative_to(ROOT) or out.exists() or intent.exists() or git("status", "--porcelain")
            or git("rev-parse", "HEAD^").decode().strip() != INITIAL_FREEZE or not git("ls-tree", head, str(PREREG.relative_to(ROOT)))):
        parser.error("run from the clean Phase 31 preregistration commit with a fresh external output")
    binding = dict(base=BASE, initial_freeze=INITIAL_FREEZE, source_commit=head, source_tree=git("rev-parse", "HEAD^{tree}").decode().strip(),
                   prereg_sha256=digest(PREREG))
    atomic(intent, binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, forbid_donor_forward() as guard:
        runs = [seed_run(Path(tmp) / str(seed), seed) for seed in SEEDS]
    names = tuple(runs[0]["gate_checks"])
    counts = {name: sum(run["gate_checks"][name] for run in runs) for name in names}
    passes = all(counts[name] == (len(SEEDS)) for name in names if name != "attribution_win")
    verdict = "PASS" if passes and counts["attribution_win"] >= 4 and not guard.donor_forward_calls else "FAIL"
    atomic(out, dict(verdict=verdict, binding=binding, passed_seeds=counts, seeds=runs, prefix_seeds=100,
                     torch_version=str(torch.__version__), python_version=platform.python_version(),
                     donor_forward_calls=guard.donor_forward_calls))
    print(json.dumps(dict(verdict=verdict, passed_seeds=counts, file=str(out))))
    raise SystemExit(verdict != "PASS")


if __name__ == "__main__":
    main()
