"""Frozen five-seed paired CPU continual-learning gate."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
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
from benchmarks.gate_custody import update
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase65_boundary_compute_gate import measure
from benchmarks.phase65_corpus import DOMAINS, sentence, windows
from benchmarks.phase71_narrow_byte_stem_gate import corpus, flag_off, replay
from benchmarks.prefix_causality_dev import run, run_boundary, run_snapshots
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.dead_wire import DeadWireAdamW
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.unified import NexusExpanseUnified

BASE = "f2be574d721b4e677d3d2fe2eeaa585c3e0ef032"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE79_DEAD_WIRE_RECYCLING_PREREG.md"
CORPUS = ROOT / "docs/PHASE65_CORPUS_MANIFEST.json"
SEEDS = range(9101, 9106)
CONTEXT, STEPS = 48, 64
FRACTION, LR = 0.35, 0.003
A, B = ("prose", "instruction"), ("code", "math")
EXCLUSIONS = ("eval_ladder_pack.jsonl", "livebench_official.jsonl")
ORIGINAL_FREEZE = "107f3c4a9851734a7dd7abfc5e3380e71d07056c"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fixtures(exclusions=()):
    fit, check, inherited = corpus()
    domains = dict(
        old_fit={key: fit[key] for key in A},
        new_fit=dict(code=fit["code"], math=fit["math"][:len(fit["code"]) * 15 // 85]),
        old_check=dict(prose=check["prose"][:1280], instruction=check["instruction"][:640]),
        new_check=dict(code=check["code"][:1600], math=check["math"][:280]),
    )
    old_and_new = set().union(*(windows(raw) for group in (fit, check) for raw in group.values()))
    anchor = bytearray()
    rng = random.Random("phase79-disjoint-salience-anchor")
    for name, size in (("prose", 1024), ("instruction", 512)):
        goal = len(anchor) + size
        for _ in range(100_000):
            if len(anchor) == goal:
                break
            sample = sentence(name, rng, "anchor").encode("utf-8")[:goal - len(anchor)]
            if windows(bytes(anchor[-31:]) + sample).isdisjoint(old_and_new):
                anchor.extend(sample)
        else:
            raise ValueError("unable to build the disjoint salience stream")
    raw_streams = {f"{split}/{domain}": raw for split, data in domains.items() for domain, raw in data.items()}
    raw_streams["salience_anchor"] = bytes(anchor)
    pairwise = {name: windows(raw) for name, raw in raw_streams.items()}
    overlaps = {}
    names = list(pairwise)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            overlaps[f"{left} vs {right}"] = len(pairwise[left] & pairwise[right])
    if any(overlaps.values()):
        raise ValueError("32-byte window leak among frozen streams")
    for group in domains.values():
        if 100 * len(group.get("math", b"")) > 15 * sum(map(len, group.values())):
            raise ValueError("frozen stream exceeds the math byte cap")
    audited = {}
    for path in exclusions:
        if path.name not in EXCLUSIONS or path.name in audited:
            raise ValueError("supply each standard exclusion pack at most once")
        excluded = windows(path.read_bytes())
        overlaps_by_stream = {name: len(data & excluded) for name, data in pairwise.items()}
        if any(overlaps_by_stream.values()):
            raise ValueError(f"frozen stream overlaps {path.name}")
        audited[path.name] = dict(sha256=digest(path), shared_32_byte_windows=overlaps_by_stream)
    fixture = dict(phase65=inherited, streams={key: dict(bytes=len(raw), sha256=sha(raw)) for key, raw in raw_streams.items()},
                   pairwise_shared_32_byte_windows=overlaps)
    return domains, bytes(anchor), fixture, dict(checked=audited, missing=[name for name in EXCLUSIONS if name not in audited])


def batches(seed, data, counts):
    rng = random.Random(seed)
    output, sampled = [], dict.fromkeys(counts, 0)
    for _ in range(STEPS):
        batch = []
        for domain, count in counts.items():
            raw = data[domain]
            for _ in range(count):
                start = rng.randrange(len(raw) - CONTEXT)
                sample = raw[start:start + CONTEXT + 1]
                batch.append(list(sample))
                sampled[domain] += len(sample)
        output.append(torch.tensor(batch))
    if sampled.get("math", 0) * 100 > 15 * sum(sampled.values()):
        raise ValueError("sampled training bytes exceed the 15% math cap")
    return output, sampled


def native_snapshot(model):
    return NexusExpanseUnified(model, default_model().reader.counts).snapshot(snapshot_quant="int8")


def model_for(seed):
    torch.manual_seed(seed)
    return NexusExpanseByteCore(dim=64, lower_dim=48, n_heads=4, n_layers=6, max_seq_len=96, ffn_mult=2,
                               dropout=0.0, boundary_upper_start=4, enable_skip=False, use_sdpa=True)


def step(model, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    logits = model.forward_neural(batch[:, :-1])[0]
    loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
    update(model, optimizer, loss)


def base(seed, fit):
    model = model_for(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    for batch in fit:
        step(model, optimizer, batch)
    return native_snapshot(model)


def train(raw, feed, anchor, *, protected):
    runtime = NexusExpanseUnified.restore(raw)
    model = runtime.backbone.train().requires_grad_(True)
    for layer in model.layers:
        layer.ffn.enable_skip = False
    started = time.perf_counter_ns()
    optimizer = (DeadWireAdamW(model, anchor, FRACTION, lr=LR, weight_decay=.01)
                 if protected else torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01))
    setup_ns = time.perf_counter_ns() - started
    durations = []
    for batch in feed:
        started = time.perf_counter_ns()
        step(model, optimizer, batch)
        durations.append(time.perf_counter_ns() - started)
    proof = None
    if protected:
        proof = optimizer.integrity()
        reference = NexusExpanseUnified.restore(raw).backbone
        targeted = {wire.name: wire for wire in optimizer.wires}
        proof["outside_projections_exact"] = all(torch.equal(parameter, before)
                                                for (name, parameter), (_, before) in
                                                zip(model.named_parameters(), reference.named_parameters(), strict=True)
                                                if name not in targeted)
        proof["changed_recycled_weights"] = sum(
            int(torch.count_nonzero(wire.model_weight.detach().flatten()[wire.selected]
                                    != reference.get_parameter(wire.name).flatten()[wire.selected]))
            for wire in optimizer.wires
        )
        encoded = native_snapshot(model)
        decoded = NexusExpanseUnified.restore(encoded).backbone
        proof["post_int8_locked_max_abs_diff"] = max(
            float((decoded.get_parameter(name)[wire.locked] - reference.get_parameter(name)[wire.locked]).abs().max())
            for name, wire in targeted.items()
        )
        optimizer.close()
    else:
        encoded = native_snapshot(model)
    return encoded, dict(setup_ns=setup_ns, step_times_ns=durations, integrity=proof)


def score(path, domains):
    raw = path.read_bytes()
    runtime = NexusExpanseUnified.restore(raw)
    model = runtime.backbone
    scores = {group: measure(model, domains[group]) for group in ("old_check", "new_check")}
    runtime.prefill(domains["old_check"]["prose"][:model.max_seq_len], adapt=False)
    footprint = dict(parameters=sum(p.numel() for p in model.parameters()), cache_bytes=runtime.stream.tensor_bytes)
    with tempfile.TemporaryDirectory(prefix="phase79-replay-") as directory:
        validation = replay(model, Path(directory))
    if validation["snapshot_sha256"] != sha(raw):
        raise ValueError("replay verified different INT8 bytes")
    return dict(**scores, footprint=footprint, snapshot_sha256=sha(raw), replay=validation)


def summarize_trial(seed, arms, telemetry, sampled):
    base, control, recycled = (arms[name] for name in ("base", "control", "recycled"))
    old = [arm["old_check"]["aggregate"] for arm in (base, control, recycled)]
    new = [arm["new_check"]["aggregate"] for arm in (base, control, recycled)]
    control_drift, recycled_drift = old[1] - old[0], old[2] - old[0]
    control_gain, recycled_gain = new[0] - new[1], new[0] - new[2]
    retention = recycled_drift <= .01 or (control_drift > 0 and recycled_drift <= .60 * control_drift)
    learning = control_gain > 0 and recycled_gain >= .75 * control_gain
    ratio = sum(telemetry["recycled"]["step_times_ns"]) / sum(telemetry["control"]["step_times_ns"])
    protected = {key: recycled[group]["domains"][key] - control[group]["domains"][key]
                 for group, keys in (("old_check", A), ("new_check", ("code",))) for key in keys}
    total = lambda row: sum(row[key]["aggregate"] * row[key]["bytes"] for key in ("old_check", "new_check"))
    drift_guard = total(recycled) >= total(control) or all(value <= 0 for value in protected.values())
    proof = telemetry["recycled"]["integrity"]
    integrity = proof["locked_max_abs_drift"] == 0.0 and proof["outside_projections_exact"]
    footprint = base["footprint"] == control["footprint"] == recycled["footprint"]
    return dict(seed=seed, arms=arms, training=telemetry, sampled_raw_bytes=sampled,
                old_domain_drift=dict(control=control_drift, recycled=recycled_drift),
                new_domain_gain=dict(control=control_gain, recycled=recycled_gain),
                new_gain_ratio=recycled_gain / control_gain if control_gain > 0 else None,
                protected_domain_deltas=protected, step_time_ratio=ratio,
                criteria=dict(retention=retention, learning=learning, anti_drift=drift_guard,
                              anti_forgetting_win=retention and learning and drift_guard, speed=ratio <= 1.15,
                              integrity=integrity, footprint=footprint,
                              exact_replay=all(arm["replay"]["passed"] for arm in arms.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "release"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args()
    out, parent, release = (value.resolve() for value in (args.out, args.parent, args.release))
    intent, work, log = (out.with_suffix(suffix) for suffix in (".intent.json", ".artifacts", ".pytest.log"))
    lineage = git(ROOT, "rev-list", "--first-parent", "--reverse", f"{BASE}..HEAD").splitlines()
    if (not lineage or lineage[0] != ORIGINAL_FREEZE or git(ROOT, "rev-parse", f"{ORIGINAL_FREEZE}^") != BASE
            or git(parent, "rev-parse", "HEAD") != BASE
            or git(release, "rev-parse", "HEAD") != RELEASE
            or any(git(path, "status", "--porcelain") for path in (ROOT, parent, release))
            or any(path.exists() for path in (out, intent, work, log)) or out.is_relative_to(ROOT)
            or any(os.environ.get(key) != value for key, value in
                   (("PYTHONHASHSEED", "0"), ("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1")))):
        parser.error("use clean frozen checkouts, single-threaded libraries and a new external receipt")
    domains, anchor, fixture, exclusions = fixtures(args.exclude)
    expected = json.loads(PROTOCOL.read_text().split("```json\n", 1)[1].split("\n```", 1)[0])
    if fixture["streams"] != expected:
        parser.error("raw-byte streams differ from the committed manifest")
    binding = dict(frozen_commit=git(ROOT, "rev-parse", "HEAD"), frozen_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   phase71_commit=BASE, original_freeze=ORIGINAL_FREEZE, release_commit=RELEASE, protocol_sha256=digest(PROTOCOL),
                   runner_sha256=digest(Path(__file__)), phase65_manifest_sha256=digest(CORPUS))
    atomic(intent, dict(**binding, fixtures=fixture, external_exclusions=exclusions))
    work.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    results, sessions = [], []
    with forbid_donor_forward() as guard:
        # Run all timed training before the regression and evaluation processes.
        for seed in SEEDS:
            old, old_bytes = batches(seed, domains["old_fit"], dict(prose=6, instruction=3))
            new, new_bytes = batches(seed, domains["new_fit"], dict(code=17, math=3))
            initial = base(seed, old)
            order = ("control", "recycled") if seed % 2 else ("recycled", "control")
            for name in order:
                train(initial, new[:2], anchor, protected=name == "recycled")
            trained = {name: train(initial, new, anchor, protected=name == "recycled") for name in order}
            folder = work / str(seed)
            folder.mkdir()
            atomic_bytes(folder / "base.pt", initial)
            for name, (raw, _proof) in trained.items():
                atomic_bytes(folder / f"{name}.pt", raw)
            telemetry = {name: trained[name][1] for name in order}
            sessions.append((seed, folder, telemetry, dict(base=old_bytes, adaptation=new_bytes)))
            print(json.dumps(dict(seed=seed, timed_ratio=sum(telemetry["recycled"]["step_times_ns"])
                                  / sum(telemetry["control"]["step_times_ns"]))), flush=True)
        with log.open("xb") as stream, subprocess.Popen(["pytest", "-q"], cwd=ROOT, stdout=stream,
                                                       stderr=subprocess.STDOUT) as suite:
            try:
                for seed, folder, telemetry, sampled in sessions:
                    arms = {name: score(folder / f"{name}.pt", domains) for name in ("base", "control", "recycled")}
                    row = summarize_trial(seed, arms, telemetry, sampled)
                    results.append(row)
                    print(json.dumps(dict(seed=seed, criteria=row["criteria"],
                                          old_domain_drift=row["old_domain_drift"], new_domain_gain=row["new_domain_gain"])),
                          flush=True)
                prefix = dict(legacy=run(), boundary=run_boundary(), narrow=run_boundary(16, 2),
                              recycled=run_snapshots([(folder / "recycled.pt").read_bytes() for _, folder, _, _ in sessions]))
                with tempfile.TemporaryDirectory(prefix="phase79-flag-off-") as folder:
                    parity = {key.replace("phase69", "phase71"): value for key, value in
                              flag_off(parent, release, Path(folder)).items()}
            except Exception:
                suite.terminate()
                raise
            print("Scoring and parity finished. Waiting for pytest.", flush=True)
            exit_code = suite.wait()
    output = log.read_text()
    last = output.strip().splitlines()[-1]
    counts = {key: sum(row["criteria"][key] for row in results) for key in results[0]["criteria"]}
    summary = dict(qualifying_seeds=counts, mean_step_time_ratio=mean(row["step_time_ratio"] for row in results),
                   mean_old_domain_drift={name: mean(row["old_domain_drift"][name] for row in results)
                                          for name in ("control", "recycled")},
                   mean_new_domain_gain={name: mean(row["new_domain_gain"][name] for row in results)
                                         for name in ("control", "recycled")})
    tests = exit_code == 0 and bool(re.fullmatch(r"\d+ passed in .+", last)) and "warnings summary" not in output
    engineering = (tests and counts["integrity"] == counts["footprint"] == counts["exact_replay"] == 5
                   and guard.donor_forward_calls == 0 and all(all(group.values()) for group in parity.values())
                   and all(row["seeds"] == 100 and row["max_diff"] == 0.0 and not row["fails"] for row in prefix.values()))
    qualified = counts["anti_forgetting_win"] >= 4 and counts["speed"] >= 4
    verdicts = dict(engineering="PASS" if engineering else "FAIL",
                    cpu_gate="PASS" if engineering and qualified else "FAIL", deployment="UNVERIFIED")
    atomic(out, dict(schema="nexus-phase79-dead-wire-recycling-dev-v1", **binding, fixtures=fixture,
                     external_exclusions=exclusions, rows=results, summary=summary, prefix=prefix, flag_off=parity,
                     pytest=dict(command="pytest -q", exit_code=exit_code, summary=last, sha256=digest(log)),
                     runtime=dict(device="cpu", python=platform.python_version(), torch=torch.__version__,
                                  elapsed_seconds=time.perf_counter() - started),
                     donor_forward_calls=guard.donor_forward_calls, **verdicts))
    print(json.dumps(dict(**verdicts, **summary)), flush=True)


if __name__ == "__main__":
    main()
