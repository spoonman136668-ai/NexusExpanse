"""Frozen offline Phase 70 gate."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase65_boundary_compute_gate import batches, cli_parity, init, measure, step, training_parity
from benchmarks.phase65_corpus import build
from benchmarks.phase69_entropy_boundary_branch_gate import boundary_flag_off
from benchmarks.prefix_causality_dev import run, run_boundary
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.fp8 import enable_fp8_training
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch, ungraded_candidate

BASE = "a0f2fb221235f51120e4c9f916ca4747a41f2d47"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
SEEDS = range(8201, 8206)
PROMPT = b"x:"
STOP = b"\0\0"
LOOPING = b"abcdefgh" * 6
CLEAN = bytes(range(33, 81))
GUARD = dict(repetition_penalty=1.15, no_repeat_ngram=8)
PROTOCOL = ROOT / "docs/PHASE70_FP8_AND_REP_GUARD_PREREG.md"


def fixture(boundary, answer, seed):
    core = NexusExpanseByteCore(dim=64, n_layers=2, ffn_mult=2, max_seq_len=64, dropout=0.0,
                               untied_readout=True, ffn_kind="dense", boundary_upper_start=1 if boundary else -1)
    backup = torch.randperm(26, generator=torch.Generator().manual_seed(seed)).tolist()
    with torch.no_grad():
        for parameter in core.parameters():
            parameter.zero_()
        core.out_norm.weight.fill_(1)
        for index, byte in enumerate(answer):
            core.pos_emb.weight[len(PROMPT) - 1 + index, index] = 1
            core.readout.weight[byte, index] = 4
            if answer == LOOPING:
                core.readout.weight[65 + backup[index % 26], index] = 2
        if answer == LOOPING:
            # Force entropy branching on the first byte, then exercise
            # distinct lane histories against the same periodic forecast.
            core.readout.weight[65:72, 0] = 4
        core.readout.weight.sub_(core.readout.weight.mean(1, keepdim=True))
    return NexusExpanseUnified(core, default_model().reader.counts).snapshot(snapshot_quant="int8")


def loop_count(raw):
    return sum(count >= 5 for count in Counter(raw[i:i + 8] for i in range(len(raw) - 7)).values())


def proposals(payload, seed, branch, fast, *, length=48, **guard):
    engine = VerifiedByteSearch(payload, always_wake=True, no_episodic=True,
                                fast_kv_cache=fast, entropy_branching=branch, **guard)
    return engine.run(PROMPT, ungraded_candidate, candidates=8, max_bytes=length,
                      stop_bytes=STOP, temperature=0.2, top_p=0.9, seed=seed)


def verify_export(model, directory):
    payload, _ = snapshot_checks(NexusExpanseUnified(model.eval(), default_model().reader.counts),
                                 snapshot_quant="int8")
    path = directory / "verified.pt"
    path.write_bytes(payload)
    try:
        result = json.loads(subprocess.check_output(
            [sys.executable, "-m", "nexus_expanse.cli", "verify", "--snapshot", str(path)], cwd=ROOT))
    finally:
        path.unlink()
    assert result["exact_state"] and not any(result["parity"].values())
    assert result["round_trip_probabilities"] == 0 and result["donor_forward_calls"] == 0
    return dict(sha256=sha256(payload).hexdigest(), native_verify=result)


def training(seed, fit, check, directory):
    data = batches(seed, fit)
    result = {}
    for enabled in (False, True):
        model = init(seed, False)
        if enabled:
            enable_fp8_training(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        for batch in data:
            step(model, optimizer, batch)
            if any(not bool(torch.isfinite(p).all()) or
                   p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                raise ValueError("nonfinite weights or gradients in a 64-update arm")
        result["fp8" if enabled else "fp32"] = dict(updates=len(data), nonfinite=0, bpb=measure(model, check),
                                                   export=verify_export(model, directory))
    result["bpb_delta"] = result["fp8"]["bpb"]["aggregate"] - result["fp32"]["bpb"]["aggregate"]
    result["domain_deltas"] = {domain: value - result["fp32"]["bpb"]["domains"][domain]
                               for domain, value in result["fp8"]["bpb"]["domains"].items()}
    return result


def decode_seed(seed):
    rows = []
    for boundary in (False, True):
        loop = fixture(boundary, LOOPING, seed)
        clean = fixture(boundary, CLEAN, seed)
        for branch in (False, True):
            before = proposals(loop, seed, branch, True)
            after = proposals(loop, seed, branch, True, **GUARD)
            untouched = proposals(clean, seed, branch, True, **GUARD)
            replay = proposals(NexusExpanseUnified.restore(loop).snapshot(snapshot_quant="int8"),
                               seed, branch, False, **GUARD) if boundary else proposals(
                                   NexusExpanseUnified.restore(loop).snapshot(snapshot_quant="int8"),
                                   seed, branch, True, **GUARD)
            assert all(r.donor_forward_calls == 0 for r in (before, after, untouched, replay))
            rows.append(dict(boundary=boundary, entropy_branching=branch,
                             fork_position=None if not branch else after.branching["fork_position"],
                             looping_before=sum(loop_count(x.raw) > 0 for x in before.candidates),
                             looping_after=sum(loop_count(x.raw) > 0 for x in after.candidates),
                             clean_preserved=sum(x.raw == CLEAN for x in untouched.candidates),
                             int8_exact=all((a.raw, a.logprob) == (b.raw, b.logprob)
                                            for a, b in zip(after.candidates, replay.candidates, strict=True))))
    return rows


def decode_prefix(*, enabled):
    payloads = {boundary: fixture(boundary, LOOPING, 8201) for boundary in (False, True)}
    failures = []
    for index in range(100):
        branch, boundary = bool(index & 1), bool(index & 2)
        options = GUARD if enabled else {}
        a = proposals(payloads[boundary], index, branch, True, length=32, **options)
        b = proposals(payloads[boundary], index, branch, True, length=48, **options)
        if any(x.raw != y.raw[:32] for x, y in zip(a.candidates, b.candidates, strict=True)):
            failures.append(index)
    return dict(seeds=100, fails=failures, max_diff=float(bool(failures)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pytest-log", type=Path, required=True)
    args = parser.parse_args()
    assert git(ROOT, "rev-parse", "HEAD^^^") == BASE and not git(ROOT, "status", "--porcelain")
    for checkout, sha in ((args.parent, BASE), (args.release, RELEASE)):
        assert git(checkout, "rev-parse", "HEAD") == sha and not git(checkout, "status", "--porcelain")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit, check, corpus = build()
    env = os.environ | dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    rows = []
    with tempfile.TemporaryDirectory(prefix="phase70-") as tmp, forbid_donor_forward() as guard:
        work = Path(tmp)
        for seed in SEEDS:
            decode = decode_seed(seed)
            trained = training(seed, fit, check, work)
            rows.append(dict(seed=seed, decode=decode, training=trained))
            print(f"{seed} BPB delta {trained['bpb_delta']:+.6f}, loops remaining "
                  f"{sum(r['looping_after'] for r in decode)}", file=sys.stderr, flush=True)
        parity = {}
        for label, checkout in (("parent", args.parent), ("v315", args.release)):
            directory = work / label
            directory.mkdir()
            parity[label] = cli_parity(directory, checkout, env) | training_parity(directory, checkout)
        parity["parent"].update(boundary_flag_off(fixture(True, CLEAN, 8201), work, args.parent))
        prefix = dict(legacy=run(), boundary=run_boundary(), fp8_configured=run(fp8_train=True),
                      fp8_boundary=run_boundary(fp8_train=True), decode_off=decode_prefix(enabled=False),
                      decode_guarded=decode_prefix(enabled=True))
    print("Running bare offline pytest -q", file=sys.stderr, flush=True)
    with args.pytest_log.open("wb") as log:
        suite = subprocess.run(["pytest", "-q"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    test_summary = args.pytest_log.read_text().splitlines()[-1]
    all_decode = [item for row in rows for item in row["decode"]]
    loops = sum(item["looping_after"] for item in all_decode)
    quality = all(item["looping_before"] == 8 and item["looping_after"] == 0 and item["clean_preserved"] == 8
                  and (not item["entropy_branching"] or item["fork_position"] is not None) for item in all_decode)
    engineering = (suite.returncode == 0 and not any(word in test_summary for word in ("skipped", "warning"))
                   and all(p["max_diff"] == 0 and not p["fails"] for p in prefix.values())
                   and all(all(items.values()) for items in parity.values())
                   and all(item["int8_exact"] for item in all_decode) and guard.donor_forward_calls == 0)
    scientific = (engineering and quality and all(row["training"]["bpb_delta"] <= 0.05
                  and (row["training"]["bpb_delta"] >= 0 or all(
                      row["training"]["domain_deltas"][domain] <= 0
                      for domain in ("code", "prose", "instruction"))) for row in rows))
    atomic(args.out, dict(schema="nexus-phase70-fp8-and-rep-guard-dev-v1", source_commit=git(ROOT, "rev-parse", "HEAD"),
                          base_commit=BASE, release_commit=RELEASE, protocol_sha256=digest(PROTOCOL),
                          runner_sha256=digest(Path(__file__)), torch=str(torch.__version__), cpu_simulation=True,
                          corpus=corpus, seeds=rows, prefix=prefix, flag_off=parity,
                          aggregate=dict(loops_remaining=loops, clean_preserved=sum(x["clean_preserved"] for x in all_decode),
                                         clean_total=len(all_decode) * 8, bpbs_within_limit=sum(
                                             x["training"]["bpb_delta"] <= 0.05 for x in rows)),
                          pytest=test_summary, donor_forward_calls=guard.donor_forward_calls,
                          engineering="PASS" if engineering else "FAIL",
                          scientific_gate="PASS" if scientific else "NO_GO", deployment="DEV_ONLY_CUDA_PENDING"))


if __name__ == "__main__":
    main()
