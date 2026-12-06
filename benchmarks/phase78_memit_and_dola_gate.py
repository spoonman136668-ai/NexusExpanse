"""Frozen five-seed CPU gate for multi-layer surgery and DoLa."""

import argparse
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.dev_artifacts import atomic, atomic_bytes, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase71_narrow_byte_stem_gate import batches
from benchmarks.phase75_nullspace_surgery_gate import build_base, check_parity, replay, scores
from benchmarks.phase75_surgery_fixture import sources, sha
from benchmarks.prefix_causality_dev import run, run_snapshots
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.weight_surgery import edit_snapshots, parse_edits

BASE = "33e12aa9e21a7fa7888f18099ffb52fc1ec83673"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
PROTOCOL = ROOT / "docs/PHASE78_MEMIT_AND_DOLA_PREREG.md"
SEEDS = range(9001, 9006)
FACTS = ((b"Amber has label A. Give Amber's label:", ord("A")),
         (b"Beryl has label B. Give Beryl's label=", ord("B")))
LATENCY_PROMPT = b"At the edge of a cedar grove, the clerk opened the ledger."
LATENCY_SUFFIX = bytes(range(32, 56))


def fact_snapshot(seed):
    torch.manual_seed(seed)
    model = NexusExpanseByteCore(dim=32, lower_dim=24, n_layers=6, n_heads=4, ffn_mult=2,
                                boundary_upper_start=4, max_seq_len=64, untied_readout=True, dropout=0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        u, v = torch.zeros(24), torch.zeros(24)
        u[:2] = torch.tensor([1., -1.])
        v[2:4] = torch.tensor([1., -1.])
        model.emb.weight[ord(":")].copy_(u)
        model.emb.weight[ord("=")].copy_(-u)
        model.boundary_up_proj.weight[0].copy_(u / 2)
        model.boundary_down_proj.weight[:, 0].copy_(2 * v)
        model.boundary_gate.fill_(math.atanh(.5))
        model.out_norm.weight.fill_(1.)
        for byte, row in ((ord("A"), .8 * v), (ord("B"), -.8 * v), (ord("X"), u), (ord("Y"), -u)):
            model.readout.weight[byte].copy_(row)
    return NexusExpanseUnified(model, default_model().reader.counts).snapshot(snapshot_quant="int8")


def probe(runtime, prompt):
    runtime.reset_context()
    return runtime.prefill(prompt, adapt=False).patch


@torch.inference_mode()
def contrast_trial(seed, raw):
    fixture = fact_snapshot(seed)
    plain = NexusExpanseUnified.restore(fixture)
    contrast = NexusExpanseUnified.restore(fixture, dola_layer=3)
    fast = NexusExpanseUnified.restore(fixture, dola_layer=3, fast_kv_cache=True)
    outcomes = []
    parity = True
    for prompt, wanted in FACTS:
        base = int(probe(plain, prompt).argmax())
        earlier = probe(contrast, prompt)
        parity &= torch.equal(earlier, probe(fast, prompt))
        outcomes.append(dict(prompt_sha256=sha(prompt), expected=wanted, baseline=base, contrast=int(earlier.argmax())))

    references = [NexusExpanseUnified.restore(raw, dola_layer=tap, fast_kv_cache=True) for tap in (-1, 3)]
    times = [[], []]
    for _ in range(2):
        for runtime in references:
            probe(runtime, LATENCY_PROMPT)
            for byte in LATENCY_SUFFIX:
                runtime.stream.append(byte)
    for round_index in range(8):
        order = (0, 1) if (seed + round_index) % 2 else (1, 0)
        for arm in order:
            runtime = references[arm]
            probe(runtime, LATENCY_PROMPT)
            start = time.perf_counter_ns()
            for byte in LATENCY_SUFFIX:
                runtime.stream.append(byte)
            times[arm].append(time.perf_counter_ns() - start)
    ratio = sum(times[1]) / sum(times[0])
    ordinary = NexusExpanseUnified.restore(raw, dola_layer=3)
    active = NexusExpanseUnified.restore(raw, dola_layer=3, fast_kv_cache=True)
    baseline = NexusExpanseUnified.restore(raw)
    observed = bytes(range(min(128, ordinary.max_seq_len + 11)))
    for byte in observed:
        a = ordinary.step(byte, adapt=False).patch
        b = active.step(byte, adapt=False).patch
        baseline.step(byte, adapt=False)
        parity &= torch.equal(a, b)
    cursor = ordinary.snapshot(snapshot_quant="int8")
    resumed = NexusExpanseUnified.restore(cursor, dola_layer=3, fast_kv_cache=True)
    parity &= resumed.snapshot(snapshot_quant="int8") == cursor
    kv_equal = ordinary.stream.tensor_bytes == active.stream.tensor_bytes == baseline.stream.tensor_bytes
    for byte in b"unseen\x00\xff":
        parity &= torch.equal(resumed.step(byte, adapt=False).patch, ordinary.step(byte, adapt=False).patch)
    counts = {arm: sum(row[arm] == row["expected"] for row in outcomes) for arm in ("baseline", "contrast")}
    return dict(fixture_sha256=sha(fixture), facts=outcomes, correct=counts,
                decode_latency_ns=dict(baseline=times[0], contrast=times[1]), decode_latency_ratio=ratio,
                replay_exact=parity, kv_unchanged=kv_equal,
                passed=parity and kv_equal and ratio <= 1.10 and counts["contrast"] >= counts["baseline"])


def edit_trial(raw, edits, anchor, heldout, folder):
    legacy = edit_snapshots(raw, edits, anchor, device="cpu")["protected"]
    spread = edit_snapshots(raw, edits, anchor, edit_layers=(4, 5), device="cpu", compare_unconstrained=True)
    arms = dict(base=(raw, None), legacy=legacy, spread=spread["protected"], unconstrained=spread["unconstrained"])
    observed = {}
    for arm, (payload, surgery) in arms.items():
        path = folder / f"{arm}.pt"
        atomic_bytes(path, payload)
        observed[arm] = dict(scores(payload, heldout), surgery=surgery, replay=replay(path))
    a, b, c, free = (observed[arm] for arm in arms)
    old_rate, new_rate = b["direct"]["exact_rate"], c["direct"]["exact_rate"]
    direct = (new_rate > old_rate and c["direct"]["bpb"] < b["direct"]["bpb"]
              and (new_rate >= .80 or (old_rate > 0 and new_rate >= 2 * old_rate)))
    para = (c["paraphrase"]["exact_rate"] >= b["paraphrase"]["exact_rate"]
            and c["paraphrase"]["bpb"] <= b["paraphrase"]["bpb"])
    heldout_bpb = a["anchor"]["aggregate"]
    drift, free_drift = (arm["anchor"]["aggregate"] - heldout_bpb for arm in (c, free))
    return dict(arms=observed, criteria=dict(direct=direct, paraphrase=para, preservation=drift <= .01 and drift < free_drift),
                protected_anchor_drift=drift, unconstrained_anchor_drift=free_drift)


def legacy_edit_parity(parent, work):
    command = [sys.executable, "-m", "nexus_expanse.cli", "edit-weights"]
    raw = work / "legacy-base.pt"
    raw.write_bytes(default_model().snapshot(snapshot_quant="int8"))
    anchor, edits = work / "legacy-anchor.bin", work / "legacy-edits.jsonl"
    anchor.write_bytes(b"Small birds gather beyond the old fence.")
    edits.write_text('{"prompt":"Tag: ","target":"A"}\n')
    options = ["--snapshot", str(raw), "--anchor-bin", str(anchor), "--edits-jsonl", str(edits)]
    receipts, outputs = [], []
    for index, checkout in enumerate((parent, ROOT)):
        path = work / f"legacy-{index}.pt"
        receipt = json.loads(subprocess.check_output([*command, *options, "--out-snapshot", str(path)], cwd=checkout))
        receipt.pop("saved_snapshot")
        receipts.append(receipt)
        outputs.append(path.read_bytes())
    return dict(receipt_equal=receipts[0] == receipts[1], int8_archive_equal=outputs[0] == outputs[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent", "release", "out"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    args = p.parse_args()
    out, parent, release = (value.resolve() for value in (args.out, args.parent, args.release))
    intent, work, log = (out.with_suffix(suffix) for suffix in (".intent.json", ".artifacts", ".pytest.log"))
    if (git(ROOT, "rev-parse", "HEAD^") != BASE or git(parent, "rev-parse", "HEAD") != BASE
            or git(release, "rev-parse", "HEAD") != RELEASE
            or any(git(path, "status", "--porcelain") for path in (ROOT, parent, release))
            or any(path.exists() for path in (out, intent, work, log)) or out.is_relative_to(ROOT)
            or any(os.environ.get(key) != value for key, value in
                   (("PYTHONHASHSEED", "0"), ("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1")))):
        p.error("use clean frozen checkouts, single-threaded libraries and a new external receipt")
    fit, data, anchor, heldout, manifest = sources()
    # Whole-stream checks for the additional hand-authored readout facts.
    from benchmarks.phase65_corpus import windows

    facts = b"\n".join(prompt + bytes((answer,)) for prompt, answer in FACTS)
    frozen_manifest = dict(phase75=manifest, factual_fixture_sha256=sha(facts),
                           latency_prompt_sha256=sha(LATENCY_PROMPT), latency_suffix_sha256=sha(LATENCY_SUFFIX))
    expected = json.loads(PROTOCOL.read_text().split("```json\n", 1)[1].split("\n```", 1)[0])
    if frozen_manifest != expected:
        p.error("fixture digests differ from the committed manifest")
    if any(windows(facts) & windows(raw) for raw in (*fit.values(), *heldout.values(), anchor, data)):
        raise ValueError("contrast fixture overlaps an existing stream")
    binding = dict(frozen_commit=git(ROOT, "rev-parse", "HEAD"), frozen_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   phase75_commit=BASE, release_commit=RELEASE, protocol_sha256=digest(PROTOCOL),
                   runner_sha256=digest(Path(__file__)), fixtures=frozen_manifest,
                   phase75_fixture_sha256=digest(ROOT / "benchmarks/phase75_surgery_fixture.py"))
    atomic(intent, binding)
    work.mkdir()
    edits = parse_edits(data)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    rows, snapshots = [], []
    with forbid_donor_forward() as guard:
        # Time DoLa without competition from regression or scoring processes.
        for seed in SEEDS:
            raw = build_base(seed, "cut4_narrow", batches(seed, fit))
            snapshots.append(raw)
            contrast = contrast_trial(seed, raw)
            rows.append(dict(seed=seed, dola=contrast, common_snapshot_sha256=sha(raw)))
            print(json.dumps(dict(seed=seed, dola=contrast["passed"], latency_ratio=contrast["decode_latency_ratio"])),
                  flush=True)
        with log.open("xb") as stream, subprocess.Popen(["pytest", "-q"], cwd=ROOT, stdout=stream,
                                                       stderr=subprocess.STDOUT) as suite:
            edited = []
            try:
                for row, raw in zip(rows, snapshots, strict=True):
                    folder = work / str(row["seed"])
                    folder.mkdir()
                    row["edit"] = edit_trial(raw, edits, anchor, heldout, folder)
                    edited.append((folder / "spread.pt").read_bytes())
                    print(json.dumps(dict(seed=row["seed"], criteria=row["edit"]["criteria"],
                                          anchor_drift=row["edit"]["protected_anchor_drift"])), flush=True)
                prefix = dict(legacy=run(), edited=run_snapshots(edited),
                              lower_dola=run_snapshots(edited, dola_layer=3),
                              upper_dola=run_snapshots(edited, dola_layer=4))
                work_parity = work / "parity"
                work_parity.mkdir()
                flag_off = {key.replace("phase71", "phase75"): values
                            for key, values in check_parity(parent, release, work_parity).items()}
                flag_off["legacy_edit_cli"] = legacy_edit_parity(parent, work_parity)
            except Exception:
                suite.terminate()
                raise
            print("CPU scoring and parity finished. Waiting for pytest.", flush=True)
            exit_code = suite.wait()
    text = log.read_text()
    last = text.strip().splitlines()[-1]
    summary = dict(
        edit_qualifying_seeds=sum(all(row["edit"]["criteria"].values()) for row in rows),
        edit_criteria_counts={key: sum(row["edit"]["criteria"][key] for row in rows)
                             for key in ("direct", "paraphrase", "preservation")},
        dola_qualifying_seeds=sum(row["dola"]["passed"] for row in rows),
        mean_protected_anchor_drift=mean(row["edit"]["protected_anchor_drift"] for row in rows),
        mean_unconstrained_anchor_drift=mean(row["edit"]["unconstrained_anchor_drift"] for row in rows),
        mean_direct_bpb={arm: mean(row["edit"]["arms"][arm]["direct"]["bpb"] for row in rows)
                         for arm in ("legacy", "spread")},
        mean_direct_rate={arm: mean(row["edit"]["arms"][arm]["direct"]["exact_rate"] for row in rows)
                          for arm in ("legacy", "spread")},
        mean_dola_latency_ratio=mean(row["dola"]["decode_latency_ratio"] for row in rows),
        factual_matches={arm: sum(row["dola"]["correct"][arm] for row in rows) for arm in ("baseline", "contrast")},
    )
    engineering = (exit_code == 0 and re.fullmatch(r"\d+ passed in .+", last) is not None
                   and "warnings summary" not in text and guard.donor_forward_calls == 0
                   and all(row["seeds"] == 100 and row["max_diff"] == 0.0 and not row["fails"] for row in prefix.values())
                   and all(all(group.values()) for group in flag_off.values())
                   and all(arm["replay"]["passed"] for row in rows for arm in row["edit"]["arms"].values())
                   and all(row["dola"]["replay_exact"] and row["dola"]["kv_unchanged"] for row in rows))
    qualified = summary["edit_qualifying_seeds"] >= 4 and summary["dola_qualifying_seeds"] == 5
    verdicts = dict(engineering="PASS" if engineering else "FAIL",
                    cpu_gate="PASS" if engineering and qualified else "FAIL",
                    cuda_135m_latency="UNVERIFIED", deployment="UNVERIFIED")
    atomic(out, dict(schema="nexus-phase78-memit-and-dola-dev-v1", **binding, rows=rows, summary=summary,
                     prefix=prefix, flag_off=flag_off,
                     pytest=dict(command="pytest -q", exit_code=exit_code, summary=last, sha256=digest(log)),
                     runtime=dict(device="cpu", torch=torch.__version__, cuda_available=torch.cuda.is_available(),
                                  elapsed_seconds=time.perf_counter() - started),
                     donor_forward_calls=guard.donor_forward_calls, **verdicts))
    print(json.dumps(dict(**verdicts, **summary)), flush=True)


if __name__ == "__main__":
    main()
