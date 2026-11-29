"""Frozen offline CPU gate for a planted causal fault and verifier error probes."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import platform
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate17_gpu_scaling_harness import git
from nexus_expanse import cli
from nexus_expanse.concept_sae import SCHEMA, collect_residuals, pack_sae, sha256
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.patching import CompactBigram
from nexus_expanse.self_monitor import DecodeMonitor, HiddenTap
from nexus_expanse.unified import NexusExpanseUnified

BASE = "7d4cad724d297abdae3df44fe8d02c73369e41fb"
PREREG = ROOT / "docs/PHASE32_SURGICAL_REPAIR_SELF_MONITOR_PREREG.md"
SEEDS = range(4301, 4306)
CONTEXT = 32
PROMPT = b"causal fault:\xff\xff\xff marker"


def invoke(*argv):
    output = io.StringIO()
    with redirect_stdout(output):
        cli.main(list(map(str, argv)))
    return json.loads(output.getvalue())


@torch.no_grad()
def planted_snapshot(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        core = NexusExpanseByteCore(n_layers=1, dim=32, n_heads=4, ffn_mult=2, dropout=0.0,
                                    max_seq_len=CONTEXT, ffn_kind="dense", untied_readout=True)
    direction = torch.zeros(core.dim)
    direction[0], direction[1] = 1.0, -1.0
    direction /= direction.norm()
    core.emb.weight[:, :2].zero_()
    core.emb.weight[255].copy_(direction * 4.0)
    core.pos_emb.weight.zero_()
    layer = core.layers[0]
    layer.attn.in_proj_weight.zero_()
    layer.attn.in_proj_bias.zero_()
    layer.attn.in_proj_weight[2 * core.dim].copy_(direction)
    layer.attn.out_proj.weight.zero_()
    layer.attn.out_proj.bias.zero_()
    layer.attn.out_proj.weight[:, 0].copy_(2.0 * direction)
    layer.ffn.fc2.weight.zero_()
    layer.ffn.fc2.bias.zero_()
    model = NexusExpanseUnified(core, CompactBigram.from_dense(np.zeros((256, 256), dtype="<u4")))
    raw = model.snapshot(snapshot_quant="int8")
    vectors = torch.stack([direction, -direction])
    dictionary = dict(schema=SCHEMA, snapshot_sha256=sha256(raw), corpus_sha256=sha256(PROMPT),
                      layer=0, window=CONTEXT, top_k=1, features=2, steps=0, fit_rows=0,
                      seed=seed, scale=1.0, mean=torch.zeros(core.dim), encoder=vectors,
                      decoder=vectors, bias=torch.tensor([-1.0, 1.0]))
    return raw, pack_sae(dictionary)


def trace_split(path, rng, per_label):
    # Record the outcome of a synthetic verifier that accepts a literal final Y.
    rows = []
    for passed in (True, False):
        for _ in range(per_label):
            prefix = bytes(rng.sample(range(32, 125), 15))
            raw = prefix + (b"Y" if passed else b"N")
            rows.append(dict(trace_hex=raw.hex(), passed=raw.endswith(b"Y")))
    rng.shuffle(rows)
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")


def detector_case(model, data):
    monitor = DecodeMonitor()
    model.reset_context()
    with HiddenTap().attach(model) as tap:
        forecast = model.prefill(b"cue:", adapt=False)
        for byte in data:
            monitor.observe(byte, forecast.mixed, tap.current())
            forecast = model.step(byte, adapt=False)
    return monitor.report()


def loop_cases(model, rng):
    model.reader.minimum_probability = 2.0
    model.no_episodic = True
    cases = []
    for period in (1, 2, 4, 8):
        loop = bytes(rng.sample(range(32, 125), period))
        normal = bytes(rng.sample(range(32, 125), 48))
        for data, expected in ((loop * (48 // period), True), (normal, False)):
            report = detector_case(model, data)
            cases.append(dict(period=period, expected=expected, flagged=report["flagged"], alerts=report["alerts"]))
    tp = sum(case["expected"] and case["flagged"] for case in cases)
    fp = sum(not case["expected"] and case["flagged"] for case in cases)
    fn = sum(case["expected"] and not case["flagged"] for case in cases)
    return dict(precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / (tp + fn), cases=cases)


def prefix_probe(model, seed):
    failures, delta = [], 0.0
    for case in range(20):
        rng = random.Random(seed * 100 + case)
        prefix = rng.randbytes(12)
        a, b, isolated = (collect_residuals(model, text, (0,), CONTEXT)[0] for text in
                          (prefix + rng.randbytes(13), prefix + rng.randbytes(13), prefix))
        error = max(float((part[:len(prefix)] - isolated).abs().max()) for part in (a, b))
        delta = max(delta, error)
        if error:
            failures.append(case)
    return dict(seeds=20, max_diff=delta, failures=failures)


def decode_parity(snapshot, seed, artifact):
    options = ("--snapshot", snapshot, "--always-wake", "--no-episodic", "--max-bytes", 16, "--seed", seed)
    generate = ("generate", *options, "--prompt-text", "The cue")
    search = ("search-verified", *options, "--prompt-text", "41+1=", "--verifier", "arithmetic",
              "--candidates", 4, "--stop-text", "z" * 16)
    output = {}
    for command in (generate, search):
        base = invoke(*command)
        watched = invoke(*command, "--self-monitor", "--monitor", artifact)
        timing_and_monitor = {"prefill_ms", "ms_per_byte", "wall_ms", "self_monitor", "candidate_monitors", "monitor_sha256"}
        output[command[0]] = (trace_equal(base, watched, timing_and_monitor)
                              and watched["self_monitor"]["hidden_observations"] > 0
                              and watched["donor_forward_calls"] == 0)
    return output


def trace_equal(a, b, ignored):
    return ({key: value for key, value in a.items() if key not in ignored}
            == {key: value for key, value in b.items() if key not in ignored})


def seed_run(directory, seed):
    directory.mkdir()
    snapshot, sae, output, holdout, train, calibrate, test, artifact = [directory / name for name in (
        "before.pt", "fault.sae.pt", "repair.pt", "retain.bin", "train.jsonl", "calibrate.jsonl", "test.jsonl",
        "verifier.monitor.pt")]
    raw, sae_bytes = planted_snapshot(seed)
    snapshot.write_bytes(raw)
    sae.write_bytes(sae_bytes)
    rng = random.Random(seed)
    holdout.write_bytes(bytes(rng.randrange(32, 125) for _ in range(256)))
    for path, size in ((train, 16), (calibrate, 8), (test, 12)):
        trace_split(path, rng, size)
    repair = invoke("repair-feature", "--snapshot", snapshot, "--sae", sae, "--feature-id", 0, "--scale", 0.0,
                    "--save-snapshot", output, "--snapshot-quant", "int8", "--prompt-hex", PROMPT.hex(),
                    "--eval-file", holdout)
    verify = invoke("verify", "--snapshot", output, "--snapshot-sha256", repair["snapshot_sha256"])
    fit = invoke("fit-monitor", "--snapshot", snapshot, "--traces-jsonl", train, "--calibration-jsonl", calibrate,
                 "--eval-jsonl", test, "--steps", 160, "--out", artifact, "--seed", seed)
    model = NexusExpanseUnified.restore(output.read_bytes(), fast_decode=True)
    loops = loop_cases(model, rng)
    prefix = prefix_probe(model, seed)
    parity = decode_parity(snapshot, seed, artifact)
    calls = sum(item["donor_forward_calls"] for item in (repair, verify, fit))
    gates = dict(
        repair_activation=repair["feature_activation_delta"] < 0.0,
        repair_retention=repair["heldout_bpb_delta"] <= 0.05,
        exact_int8=(verify["status"] == "PASS" and verify["snapshot_quant"] == "int8"
                    and verify["exact_state"] and verify["round_trip_probabilities"] == 0.0
                    and all(value == 0.0 for value in verify["parity"].values())),
        detector=loops["precision"] == loops["recall"] == 1.0,
        verifier_probe=min(fit["heldout"]["accuracy"], fit["heldout"]["auroc"]) > 0.5,
        exact_prefix=prefix["max_diff"] == 0.0,
        default_decode=all(parity.values()),
        zero_donor=calls == 0,
    )
    return dict(seed=seed, gates=gates, snapshot_sha256=digest(snapshot), sae_sha256=digest(sae),
                repaired_sha256=digest(output), monitor_sha256=digest(artifact),
                repair={key: repair[key] for key in ("before", "after", "feature_activation_delta", "target_logit_delta",
                                                     "heldout_bpb_delta", "verification", "requested_update_rank",
                                                     "requested_update_singular_value")},
                fit={key: fit[key] for key in ("train", "calibration", "heldout", "traces_sha256",
                                              "calibration_sha256", "eval_sha256")},
                loop_detector=loops, prefix=prefix, native_parity=parity, donor_forward_calls=calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out.resolve()
    intent = out.with_suffix(".intent.json")
    head = git("rev-parse", "HEAD").decode().strip()
    if (out.is_relative_to(ROOT) or out.exists() or intent.exists() or git("status", "--porcelain")
            or git("rev-parse", "HEAD^").decode().strip() != BASE or not git("ls-tree", head, str(PREREG.relative_to(ROOT)))):
        parser.error("run from the clean Phase 32 preregistration commit with a fresh external output")
    binding = dict(base=BASE, source_commit=head, source_tree=git("rev-parse", "HEAD^{tree}").decode().strip(),
                   prereg_sha256=digest(PREREG))
    atomic(intent, binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(dir=out.parent) as root, forbid_donor_forward() as donor:
        rows = [seed_run(Path(root) / str(seed), seed) for seed in SEEDS]
    counts = {name: sum(row["gates"][name] for row in rows) for name in rows[0]["gates"]}
    pass_gate = all(value >= (4 if name in ("repair_activation", "verifier_probe") else 5)
                    for name, value in counts.items())
    verdict = "PASS" if pass_gate and not donor.donor_forward_calls else "FAIL"
    atomic(out, dict(verdict=verdict, binding=binding, passed_seeds=counts, seeds=rows, prefix_seeds=100,
                     donor_forward_calls=donor.donor_forward_calls, torch_version=str(torch.__version__),
                     python_version=platform.python_version()))
    print(json.dumps(dict(verdict=verdict, passed_seeds=counts, file=str(out))))
    raise SystemExit(verdict != "PASS")


if __name__ == "__main__":
    main()
