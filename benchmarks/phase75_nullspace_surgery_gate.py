"""Frozen CPU gate for native null-space protected upper FFN edits."""

import argparse
from contextlib import redirect_stdout
import io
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
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from benchmarks.dev_artifacts import atomic, atomic_bytes, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase65_boundary_compute_gate import measure, step
from benchmarks.phase71_narrow_byte_stem_gate import batches, flag_off
from benchmarks.phase75_surgery_fixture import TASKS, sources
from benchmarks.prefix_causality_dev import run, run_snapshots
from nexus_expanse.cli import default_model, verify_command
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.weight_surgery import Edit, edit_snapshots, parse_edits

BASE = "f2be574d721b4e677d3d2fe2eeaa585c3e0ef032"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE75_NULLSPACE_SURGERY_PREREG.md"
MANIFEST = ROOT / "docs/PHASE65_CORPUS_MANIFEST.json"
FIXTURE = ROOT / "benchmarks/phase75_surgery_fixture.py"
SEEDS = range(8701, 8706)
GEOMETRIES = ("dense", "cut4", "cut4_narrow")
ARMS = ("base", "protected", "unconstrained")
CONTEXT = 96


def build_base(seed, geometry, fit_batches):
    torch.manual_seed(seed)
    dense = geometry == "dense"
    model = NexusExpanseByteCore(
        dim=64, lower_dim=48 if geometry == "cut4_narrow" else 0, n_layers=6, n_heads=4,
        boundary_upper_start=-1 if dense else 4, ffn_mult=2, max_seq_len=CONTEXT, dropout=0.0,
        enable_skip=False, use_sdpa=True, ffn_kind="dense" if dense else "monarch",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for batch in fit_batches:
        step(model, optimizer, batch)
    return NexusExpanseUnified(model, default_model().reader.counts).snapshot(snapshot_quant="int8")


@torch.inference_mode()
def outcome(runtime, prompt, target):
    raw = torch.tensor([list(prompt + target[:-1])])
    logits = runtime.forward_neural(raw)[0][0, len(prompt) - 1:]
    nll = float(F.cross_entropy(logits.double(), torch.tensor(list(target)), reduction="sum"))
    # Use the native deployed next-byte distribution without memory or patch folding.
    runtime.reset_context()
    forecast = runtime.prefill(prompt, adapt=False)
    predicted = bytearray()
    for _ in target:
        byte = int(forecast.patch.argmax())
        predicted.append(byte)
        forecast = runtime.step(byte, adapt=False)
    return dict(expected_hex=target.hex(), greedy_hex=predicted.hex(), exact=bytes(predicted) == target,
                nll_sum=nll, target_bytes=len(target))


def scores(raw, heldout):
    runtime = NexusExpanseUnified.restore(raw)
    runtime.no_episodic = True
    runtime.reader.minimum_probability = 2.0
    tasks = []
    for domain, prompt, para, target in TASKS:
        tasks.append(dict(domain=domain, direct=outcome(runtime, prompt, target),
                          paraphrase=outcome(runtime, para, target)))
    result = {}
    for mode in ("direct", "paraphrase"):
        rows = [task[mode] for task in tasks]
        nll = sum(row["nll_sum"] for row in rows) / sum(row["target_bytes"] for row in rows)
        result[mode] = dict(nll_per_byte=nll, bpb=nll / math.log(2), exact_rate=mean(r["exact"] for r in rows))
    return dict(tasks=tasks, **result, anchor=measure(runtime.backbone, heldout))


def native_verify(path):
    captured = io.StringIO()
    with redirect_stdout(captured):
        verify_command(SimpleNamespace(snapshot=path, snapshot_sha256=digest(path), snapshot_quant=None,
                                       save_snapshot=None))
    return json.loads(captured.getvalue())


@torch.inference_mode()
def replay(path):
    raw = path.read_bytes()
    verified = native_verify(path)
    regular = NexusExpanseUnified.restore(raw)
    boundary = regular.backbone.boundary_gate is not None
    limit = regular.max_seq_len
    observed = bytes(range(min(limit + 7, 128)))
    full_data = observed if boundary else observed[:limit]
    full = regular.forward_neural(torch.tensor([list(full_data)]))[0][0]
    normal = [regular.stream.append(byte) for byte in observed]
    normal_diff = max(float((a - b).abs().max()) for a, b in zip(full, normal[:len(full)], strict=True))
    first, second = (NexusExpanseUnified.restore(raw, fast_kv_cache=True) for _ in range(2))
    repack = first.snapshot(snapshot_quant="int8") == raw
    alt = [first.stream.append(byte) for byte in observed]
    same_fast_diff = max(float((a - second.stream.append(byte)).abs().max())
                         for a, byte in zip(alt, observed, strict=True))
    cross_cache_diff = max(float((a - b).abs().max()) for a, b in zip(normal, alt, strict=True))
    regular.reset_context()
    first.reset_context()
    normal_prefill = regular.prefill(observed, adapt=False).patch
    fast_prefill = first.prefill(observed, adapt=False).patch
    prefill_diff = float((normal_prefill - fast_prefill).abs().max())
    cursor = first.snapshot(snapshot_quant="int8")
    resumed = NexusExpanseUnified.restore(cursor, fast_kv_cache=True)
    resume_diff = max(float((first.step(byte, adapt=False).patch - resumed.step(byte, adapt=False).patch).abs().max())
                      for byte in b"resume\x00\xff")
    exact = (verified["status"] == "PASS" and verified["exact_state"] and verified["donor_forward_calls"] == 0
             and repack and normal_diff == same_fast_diff == resume_diff == 0.0
             and (not boundary or cross_cache_diff == prefill_diff == 0.0))
    return dict(verified=verified, ordinary_logit_diff=normal_diff, fast_rebuild_diff=same_fast_diff,
                ordinary_vs_fast_diff=cross_cache_diff, prefill_diff=prefill_diff, cursor_resume_diff=resume_diff,
                int8_repack_exact=repack, boundary=boundary, passed=exact)


def trial(seed, geometry, fit_batches, edits, anchor, heldout, work):
    raw = build_base(seed, geometry, fit_batches)
    edited = edit_snapshots(raw, edits, anchor, compare_unconstrained=True)
    variants = dict(base=(raw, None), **edited)
    results, paths = {}, {}
    for name, (payload, detail) in variants.items():
        path = work / f"{name}.pt"
        atomic_bytes(path, payload)
        paths[name] = path
        results[name] = dict(scores(payload, heldout), surgery=detail, replay=replay(path))
    a, b, c = (results[name] for name in ARMS)
    direct = b["direct"]["nll_per_byte"] - a["direct"]["nll_per_byte"]
    direct_match = b["direct"]["exact_rate"] - a["direct"]["exact_rate"]
    para = b["paraphrase"]["bpb"] - a["paraphrase"]["bpb"]
    para_match = b["paraphrase"]["exact_rate"] - a["paraphrase"]["exact_rate"]
    drift = b["anchor"]["aggregate"] - a["anchor"]["aggregate"]
    unconstrained = c["anchor"]["aggregate"] - a["anchor"]["aggregate"]
    requirements = dict(direct=b["direct"]["exact_rate"] >= 0.80 or (direct <= -2.0 and direct_match > 0),
                        paraphrase=(para < 0 and para_match >= 0) or (para <= 0 and para_match > 0),
                        preservation=drift <= 0.01)
    report = dict(geometry=geometry, arms=results, criteria=requirements, direct_nll_delta=direct,
                  direct_match_delta=direct_match, paraphrase_bpb_delta=para, paraphrase_match_delta=para_match,
                  protected_anchor_drift=drift, unconstrained_anchor_drift=unconstrained)
    return report, paths


def production_smoke(work):
    """Exercise a full native edit at the requested 1024/768 width and cut 4."""
    torch.manual_seed(8750)
    model = NexusExpanseByteCore(dim=1024, lower_dim=768, n_layers=6, n_heads=4, ffn_mult=2,
                                max_seq_len=16, boundary_upper_start=4, dropout=0.0)
    raw = NexusExpanseUnified(model, default_model().reader.counts).snapshot(snapshot_quant="int8")
    encoded, metrics = edit_snapshots(raw, [Edit(b"Set label: ", b"K")], b"A fern at the dock.")["protected"]
    path = work / "cut4-lower768.pt"
    atomic_bytes(path, encoded)
    return dict(dim=1024, lower_dim=768, cut=4, edit=metrics, replay=replay(path))


def check_parity(parent, release, directory):
    legacy = {key.replace("phase69_", "phase71_"): result for key, result
              in flag_off(parent, release, directory).items()}
    source = """
import sys
from pathlib import Path
import torch
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.unified import NexusExpanseUnified
torch.manual_seed(75)
torch.set_num_threads(1)
model = NexusExpanseByteCore(dim=32, lower_dim=24, n_layers=6, ffn_mult=2, max_seq_len=16,
                            boundary_upper_start=4, dropout=0.0)
runtime = NexusExpanseUnified(model, default_model().reader.counts)
folder = Path(sys.argv[1])
raw = bytes(range(24))
with torch.inference_mode():
    torch.save(runtime.forward_neural(torch.tensor([list(raw)]))[0], folder / "logits.pt")
for quant in ("fp32", "int8"):
    encoded = runtime.snapshot(snapshot_quant=quant)
    (folder / (quant + ".pt")).write_bytes(encoded)
    active = NexusExpanseUnified.restore(encoded, fast_kv_cache=True)
    active.prefill(raw)
    (folder / (quant + "-cursor.pt")).write_bytes(active.snapshot(snapshot_quant=quant))
"""
    paths = (directory / "narrow-parent", directory / "narrow-current")
    for path, checkout in zip(paths, (parent, ROOT), strict=True):
        path.mkdir()
        subprocess.run([sys.executable, "-c", source, str(path)], cwd=checkout, check=True)
    legacy["phase71_narrow"] = {path.name: digest(path) == digest(paths[1] / path.name)
                                for path in sorted(paths[0].iterdir())}
    return legacy


def summarize(rows):
    trials = [r for seed in rows for r in seed["geometries"]]
    counts = {metric: sum(seed["criteria"][metric] for seed in rows)
              for metric in ("direct", "paraphrase", "preservation")}
    protected_drift = mean(r["protected_anchor_drift"] for r in trials)
    free_drift = mean(r["unconstrained_anchor_drift"] for r in trials)
    protected_leakage, free_leakage = (
        mean(r["arms"][name]["surgery"]["projector_anchor_rms"] for r in trials)
        for name in ("protected", "unconstrained")
    )
    projector = dict(protected_mean_drift=protected_drift, unconstrained_mean_drift=free_drift,
                     protected_mean_anchor_output_rms=protected_leakage,
                     unconstrained_mean_anchor_output_rms=free_leakage,
                     benefit=protected_drift < free_drift and protected_leakage < free_leakage)
    return dict(qualifying_seeds=counts, projector=projector,
                direct_match_mean={name: mean(r["arms"][name]["direct"]["exact_rate"] for r in trials)
                                   for name in ARMS},
                mean_protected_direct_nll_delta=mean(r["direct_nll_delta"] for r in trials),
                mean_protected_paraphrase_bpb_delta=mean(r["paraphrase_bpb_delta"] for r in trials),
                max_protected_anchor_drift=max(r["protected_anchor_drift"] for r in trials))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "release"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    out, parent, release = (path.resolve() for path in (args.out, args.parent, args.release))
    intent, work, test_log = (out.with_suffix(s) for s in (".intent.json", ".artifacts", ".pytest.log"))
    if (git(ROOT, "rev-parse", "HEAD^") != BASE or git(parent, "rev-parse", "HEAD") != BASE
            or git(release, "rev-parse", "HEAD") != RELEASE
            or any(git(path, "status", "--porcelain") for path in (ROOT, parent, release))
            or any(path.exists() for path in (out, intent, work, test_log))
            or out.is_relative_to(ROOT) or os.environ.get("PYTHONHASHSEED") != "0"):
        parser.error("use a clean frozen direct child, clean comparison checkouts and a new external receipt")
    fit, data, anchor, heldout, manifest = sources()
    binding = dict(frozen_commit=git(ROOT, "rev-parse", "HEAD"), frozen_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   phase71_commit=BASE, release_commit=RELEASE, protocol_sha256=digest(PROTOCOL),
                   runner_sha256=digest(Path(__file__)), fixture_sha256=digest(FIXTURE),
                   corpus_manifest_sha256=digest(MANIFEST), fixtures=manifest)
    atomic(intent, binding)
    work.mkdir()
    atomic_bytes(work / "edits.jsonl", data)
    atomic_bytes(work / "projection-anchor.bin", anchor)
    edits = parse_edits(data)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, saved = [], {geometry: {arm: [] for arm in ARMS} for geometry in GEOMETRIES}
    with forbid_donor_forward() as guard, test_log.open("xb") as log, subprocess.Popen(
        ["pytest", "-q"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
    ) as suite:
        for seed in SEEDS:
            fit_batches = batches(seed, fit)
            results = []
            for name in GEOMETRIES:
                folder = work / str(seed) / name
                folder.mkdir(parents=True)
                report, paths = trial(seed, name, fit_batches, edits, anchor, heldout, folder)
                results.append(report)
                for arm, path in paths.items():
                    saved[name][arm].append(path)
                print(json.dumps(dict(seed=seed, geometry=name, criteria=report["criteria"],
                                      direct_rate=report["arms"]["protected"]["direct"]["exact_rate"],
                                      paraphrase_delta=report["paraphrase_bpb_delta"],
                                      anchor_drift=report["protected_anchor_drift"])), flush=True)
            rows.append(dict(seed=seed, geometries=results,
                             criteria={key: all(r["criteria"][key] for r in results)
                                       for key in ("direct", "paraphrase", "preservation")}))
        production = production_smoke(work)
        print(json.dumps(dict(production_width=production["lower_dim"], production_replay=production["replay"]["passed"])),
              flush=True)
        prefix = dict(legacy=run())
        for geometry, variants in saved.items():
            # Cover both edited arms with 100 probes each, cycling over seeds.
            for arm in ("protected", "unconstrained"):
                prefix[f"{geometry}_{arm}"] = run_snapshots([path.read_bytes() for path in variants[arm]])
        with tempfile.TemporaryDirectory(prefix="phase75-parity-") as temp:
            legacy = check_parity(parent, release, Path(temp))
        pytest_exit = suite.wait()
    test_summary = test_log.read_text().strip().splitlines()[-1]
    tests = dict(command="pytest -q", exit_code=pytest_exit, summary=test_summary,
                 log_sha256=digest(test_log), passed=pytest_exit == 0 and bool(re.fullmatch(r"\d+ passed in .+", test_summary)))
    summary = summarize(rows)
    counts = summary["qualifying_seeds"]
    engineering = (tests["passed"] and guard.donor_forward_calls == 0 and production["replay"]["passed"]
                   and all(p["seeds"] == 100 and p["max_diff"] == 0.0 and not p["fails"] for p in prefix.values())
                   and all(all(checks.values()) for checks in legacy.values())
                   and all(arm["replay"]["passed"] for row in rows for r in row["geometries"]
                           for arm in r["arms"].values()))
    scientific = (counts["direct"] >= 4 and counts["paraphrase"] >= 4 and counts["preservation"] == 5
                  and summary["projector"]["benefit"])
    atomic(out, dict(schema="nexus-phase75-nullspace-surgery-dev-v1", **binding,
                     runtime=dict(device="cpu", python=platform.python_version(), torch=str(torch.__version__),
                                  threads=1), geometry=dict(dim=64, lower_dim=48, layers=6, boundary_cut=4,
                                                           context=CONTEXT, base_training_updates=64),
                     rows=rows, production_geometry=production, prefix=prefix, flag_off=legacy, pytest=tests,
                     summary=summary, donor_forward_calls=guard.donor_forward_calls,
                     engineering="PASS" if engineering else "FAIL", scientific="PASS" if scientific else "FAIL",
                     gate="PASS" if engineering and scientific else "FAIL"))
    print(test_summary)


if __name__ == "__main__":
    main()
