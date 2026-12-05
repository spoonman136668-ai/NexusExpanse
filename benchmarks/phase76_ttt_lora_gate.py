"""Frozen, synthetic five-seed CPU development gate for prompt-local LoRA."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import mean
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.prefix_causality_dev import run as dense_prefix, run_boundary
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.ttt_lora import TTTOptions, adapted_runtime, fit
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch

BASE = "f2be574d721b4e677d3d2fe2eeaa585c3e0ef032"
RELEASE = "cfd3308d988a2901ef4f95a454d0f6ab42f8439c"
SEEDS = range(8801, 8806)
DOMAINS = ("code", "prose", "instruction")
GEOMETRY = dict(dim=32, n_heads=4, n_layers=6, ffn_mult=2, max_seq_len=96, dropout=0.0,
                boundary_upper_start=4, boundary_stride_cap=4, use_sdpa=True, untied_readout=True)
TTT = TTTOptions(steps=6, rank=8, lr=1e-3)
ARM_A = TTTOptions()
PROTOCOL = ROOT / "docs/PHASE76_TTT_LORA_PREREG.md"
ANCHOR = b"Stormglass shimmered beneath the cliff stair. A muted beacon swept the sea."
EXCLUSION_NAMES = ("eval_ladder_pack.jsonl", "livebench_official.jsonl")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def examples(split, domain, count):
    for index in range(count):
        raw = sha(f"phase76:{split}:{domain}:{index}".encode())
        name = "".join(chr(97 + int(value, 16)) for value in raw[:6])
        answer = "".join(chr(97 + int(value, 16)) for value in raw[6:10])
        if domain == "code":
            prompt = f'def {name}(): return "{answer}"\nassert {name}() == "'
        elif domain == "prose":
            prompt = f'The courier {name} uses the call sign {answer}.\nCall sign of {name}: '
        else:
            prompt = f'Set {name} to {answer}. Reply with value.\n{name}='
        yield prompt.encode("utf-8"), answer.encode("utf-8")


def windows(raw):
    return {raw[start:start + 32] for start in range(len(raw) - 31)}


def corpus(exclusions):
    train = {domain: tuple(examples("fit", domain, 24)) for domain in DOMAINS}
    check = {domain: tuple(examples("check", domain, 6)) for domain in DOMAINS}
    summaries = {}
    fit_windows, check_windows = set(), set()
    check_rows = []
    for split, groups, combined in (("fit", train, fit_windows), ("check", check, check_windows)):
        for domain, rows in groups.items():
            raw = b"\n".join(prompt + answer for prompt, answer in rows)
            combined.update(windows(raw))
            summaries[f"{split}/{domain}"] = dict(sha256=sha(raw), bytes=len(raw), rows=len(rows))
            if split == "check":
                check_rows.extend((domain, prompt, answer) for prompt, answer in rows)
    anchor_windows = windows(ANCHOR)
    overlaps = dict(fit_check=len(fit_windows & check_windows), fit_anchor=len(fit_windows & anchor_windows),
                    check_anchor=len(check_windows & anchor_windows))
    external = {}
    for path in exclusions:
        raw = path.read_bytes()
        if path.name not in EXCLUSION_NAMES or path.name in external:
            raise ValueError("supply each standard exclusion pack at most once")
        excluded = windows(raw)
        external[path.name] = dict(sha256=sha(raw), bytes=len(raw))
        for label, group in (("fit", fit_windows), ("check", check_windows), ("anchor", anchor_windows)):
            overlaps[f"{label}/{path.name}"] = len(group & excluded)
    fit_answers = {answer for rows in train.values() for _, answer in rows}
    overlaps["fit_check_exact_answer_values"] = len(fit_answers & {answer for _, _, answer in check_rows})
    if any(overlaps.values()):
        raise ValueError("32-byte isolation audit failed")
    manifest = dict(splits=summaries, math_bytes=0, math_share=0.0, anchor_sha256=sha(ANCHOR))
    return train, check_rows, manifest, dict(overlaps=overlaps, external=external,
                                             external_complete=set(external) == set(EXCLUSION_NAMES))


def build_snapshot(seed, groups):
    torch.manual_seed(seed)
    model = NexusExpanseByteCore(**GEOMETRY)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = random.Random(seed)
    length = 40
    for _ in range(48):
        batch = []
        for domain in DOMAINS:
            for prompt, answer in rng.sample(groups[domain], 4):
                raw = prompt + answer
                start = rng.randrange(len(raw) - length)
                batch.append(list(raw[start:start + length + 1]))
        tokens = torch.tensor(batch)
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_neural(tokens[:, :-1], tokens[:, 1:])[0]
        F.cross_entropy(logits.reshape(-1, 256), tokens[:, 1:].reshape(-1)).backward()
        optimizer.step()
    return NexusExpanseUnified(model, default_model().reader.counts).snapshot(snapshot_quant="int8")


def answer_score(model, prompt, answer):
    model.reset_context()
    forecast = model.prefill(prompt).mixed
    bits = []
    for byte in answer:
        bits.append(-math.log2(max(float(forecast[byte]), math.ulp(0.0))))
        forecast = model.step(byte, adapt=False).mixed
    return math.fsum(bits)


def answer_decode(model, prompt, count):
    model.reset_context()
    forecast = model.prefill(prompt).mixed
    generated = bytearray()
    for _ in range(count):
        byte = int(forecast.argmax())
        generated.append(byte)
        forecast = model.step(byte, adapt=False).mixed
    return bytes(generated)


def anchor_bpb(model):
    result = answer_score(model, ANCHOR[:20], ANCHOR[20:]) / (len(ANCHOR) - 20)
    model.reset_context()
    model.reader.deep_calls = 0
    return result


def score(seed, snapshot, rows):
    measures, checks = [], []
    with forbid_donor_forward() as donor:
        runtime = NexusExpanseUnified.restore(snapshot)
        runtime.no_episodic = True
        weights = sum(parameter.numel() for parameter in runtime.backbone.parameters())
        initial = anchor_bpb(runtime)
        # Compare cold and immediately-after-A decoding on a single runtime object.
        prompt_b, answer_b = rows[-1][1:]
        with adapted_runtime(runtime, prompt_b, TTT):
            fresh_b = answer_decode(runtime, prompt_b, len(answer_b))
        for domain, prompt, answer in rows:
            observed = dict(domain=domain, prompt_sha256=sha(prompt), answer_sha256=sha(answer), bytes=len(answer))
            for label, options in (("a", ARM_A), ("b", TTT)):
                started = time.perf_counter_ns()
                adapter = fit(runtime.backbone, prompt, options) if options.steps else None
                adaptation_ns = time.perf_counter_ns() - started if options.steps else 0
                with adapted_runtime(runtime, prompt, options, adapter, fitted=True):
                    started = time.perf_counter_ns()
                    decoded = answer_decode(runtime, prompt, len(answer))
                    decode_ns = time.perf_counter_ns() - started
                    bits = answer_score(runtime, prompt, answer)
                if not options.steps:
                    runtime.reset_context()
                    runtime.reader.deep_calls = 0
                observed[label] = dict(bits=bits, exact_match=decoded == answer, adaptation_ns=adaptation_ns,
                                       decode_ns=decode_ns)
            checks.append(runtime.snapshot(snapshot_quant="int8") == snapshot)
            measures.append(observed)
        with adapted_runtime(runtime, prompt_b, TTT):
            after_a = answer_decode(runtime, prompt_b, len(answer_b))
        final = anchor_bpb(runtime)
        fast = VerifiedByteSearch(snapshot, no_episodic=True, ttt_steps=6, fast_kv_cache=True)
        regular = VerifiedByteSearch(snapshot, no_episodic=True, ttt_steps=6)
        trace = regular.forecast_trace(prompt_b, answer_b)
        replay = torch.equal(trace, fast.forecast_trace(prompt_b, answer_b))
        replay &= torch.equal(trace, VerifiedByteSearch(snapshot, no_episodic=True, ttt_steps=6)
                              .forecast_trace(prompt_b, answer_b))
    aggregate = {}
    for key in (*DOMAINS, "all"):
        group = [row for row in measures if key == "all" or row["domain"] == key]
        total = sum(row["bytes"] for row in group)
        aggregate[key] = {arm: dict(bpb=math.fsum(row[arm]["bits"] for row in group) / total,
                                    matches=sum(row[arm]["exact_match"] for row in group))
                          for arm in ("a", "b")}
    summary = aggregate["all"]
    protected = all(aggregate[key]["b"]["bpb"] <= aggregate[key]["a"]["bpb"] for key in DOMAINS)
    win = summary["a"]["bpb"] - summary["b"]["bpb"] >= 0.05
    win &= summary["b"]["matches"] >= summary["a"]["matches"] and protected
    return dict(seed=seed, snapshot_sha256=sha(snapshot), rows=measures, aggregate=aggregate,
                protected_domains_nonregressing=protected, win=win, snapshot_exact=all(checks),
                anchor_before=initial, anchor_after=final, anchor_exact=initial == final,
                cross_prompt_exact=fresh_b == after_a, fast_int8_exact=replay,
                donor_forward_calls=donor.donor_forward_calls, fit_parameters=weights,
                gpu_work_proxy_flops=[6 * weights * (len(prompt) - 1) * TTT.steps for _, prompt, _ in rows])


def adapted_prefix(raw):
    maximum = 0.0
    # Hold the observed prompt fixed across each comparison. Later bytes are
    # supplied to the decoder only after fitting and cannot change the fit.
    engine = VerifiedByteSearch(raw, no_episodic=True, ttt_steps=6)
    for probe in range(100):
        data = hashlib.sha256(f"phase76-prefix:{probe}".encode()).digest()
        prompt = b"bound context: " + data[:8]
        left = engine.forecast_trace(prompt, data[8:18])
        right = engine.forecast_trace(prompt, data[8:13] + data[23:28])
        maximum = max(maximum, float((left[:6] - right[:6]).abs().max()))
    return dict(probes=100, max_diff=maximum)


def cli(checkout, args):
    raw = subprocess.check_output([sys.executable, "-m", "nexus_expanse.cli", *map(str, args)], cwd=checkout)
    row = json.loads(raw)
    for key in ("wall_ms", "wall_seconds", "bytes_per_second", "prefill_ms", "ms_per_byte", "git_commit_sha"):
        row.pop(key, None)
    return json.dumps(row, separators=(",", ":"), allow_nan=False).encode()


def flag_off(base, release, work, raw):
    dense = work / "dense.pt"
    dense.write_bytes(default_model().snapshot(snapshot_quant="int8"))
    boundary = work / "boundary.pt"
    boundary.write_bytes(raw)
    pack = work / "task.jsonl"
    pack.write_text('{"id":"fixture","suite":"gsm8k","prompt":"1+1=","answer":"2","max_bytes":3}\n')
    outcomes = {}
    for label, root, snapshot in (("phase71_dense", base, dense), ("phase71_boundary", base, boundary),
                                  ("release_dense", release, dense)):
        opts = ("--snapshot", snapshot)
        commands = (
            ("generate", *opts, "--prompt-text", "local prompt", "--max-bytes", 3),
            ("search-verified", *opts, "--prompt-text", "1+1=", "--verifier", "arithmetic", "--candidates", 1,
             "--max-bytes", 3),
            ("eval-ladder", *opts, "--tasks-jsonl", pack),
        )
        outcomes[label] = {
            command[0]: cli(root, command) == cli(ROOT, command) == cli(ROOT, (*command, "--ttt-steps", 0))
            for command in commands
        }
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args()
    out = args.out.resolve()
    log = out.with_suffix(".pytest.log")
    for root, expected in ((args.base, BASE), (args.release, RELEASE)):
        if git(root, "rev-parse", "HEAD") != expected or git(root, "status", "--porcelain"):
            parser.error("use the exact clean reference checkouts")
    if (git(ROOT, "rev-parse", "HEAD^") != BASE or git(ROOT, "status", "--porcelain")
            or out.is_relative_to(ROOT) or out.exists() or log.exists() or os.environ.get("PYTHONHASHSEED") != "0"):
        parser.error("use the clean frozen child of Phase 71 and a fresh external output with PYTHONHASHSEED=0")
    train, rows, manifest, isolation = corpus(args.exclude)
    expected = json.loads(PROTOCOL.read_text().split("```json\n", 1)[1].split("\n```", 1)[0])
    if manifest != expected:
        parser.error("corpus does not match the frozen manifest")
    binding = dict(frozen_commit=git(ROOT, "rev-parse", "HEAD"), frozen_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   base_commit=BASE, release_commit=RELEASE, protocol_sha256=digest(PROTOCOL),
                   runner_sha256=digest(Path(__file__)), python=platform.python_version(), torch=torch.__version__)
    atomic(out.with_suffix(".intent.json"), dict(**binding, corpus=manifest, isolation=isolation))
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with log.open("xb") as output, subprocess.Popen(["pytest", "-q"], cwd=ROOT, stdout=output,
                                                   stderr=subprocess.STDOUT) as pytest:
        results = []
        for seed in SEEDS:
            raw = build_snapshot(seed, train)
            results.append(score(seed, raw, rows))
            print(f"{seed} scored", flush=True)
        prefix = dict(dense=dense_prefix(), boundary=run_boundary(), narrow=run_boundary(16, 2),
                      adapted=adapted_prefix(raw))
        with tempfile.TemporaryDirectory(prefix="nexus-phase76-flag-off-") as directory:
            parity = flag_off(args.base, args.release, Path(directory), raw)
        print("CPU measurements and parity checked. Waiting for pytest.", flush=True)
        exit_code = pytest.wait()
    log_text = log.read_text()
    passes = sum(row["win"] for row in results)
    engineering = (exit_code == 0 and "warnings summary" not in log_text
                   and all(row["max_diff"] == 0.0 for row in prefix.values())
                   and all(all(row.values()) for row in parity.values())
                   and all(row["snapshot_exact"] and row["anchor_exact"] and row["cross_prompt_exact"]
                           and row["fast_int8_exact"] and row["donor_forward_calls"] == 0 for row in results))
    latency = {
        "adaptation_cpu_ms_mean": mean(row["b"]["adaptation_ns"] for result in results for row in result["rows"]) / 1e6,
        "decode_cpu_ms_all_prompts": {arm: sum(row[arm]["decode_ns"] for result in results
                                             for row in result["rows"]) / 1e6 for arm in ("a", "b")},
        "gpu_compute_only_ms_mean_at_assumed_1_tflops": mean(
            flops for result in results for flops in result["gpu_work_proxy_flops"]) / 1e9,
        "gpu_measured": False,
    }
    receipt = dict(schema="nexus-phase76-ttt-lora-dev-v1", **binding, corpus=manifest, isolation=isolation,
                   geometry=GEOMETRY, seeds=results, winning_seeds=passes, latency=latency, prefix=prefix,
                   flag_off=parity, pytest=dict(command="pytest -q", exit_code=exit_code,
                                              summary=log_text.strip().splitlines()[-1], sha256=digest(log)),
                   engineering="PASS" if engineering else "FAIL",
                   cpu_gate="PASS" if engineering and passes >= 4 else "FAIL",
                   scientific="UNVERIFIED", deployment="UNVERIFIED", elapsed_seconds=time.perf_counter() - started)
    atomic(out, receipt)
    print(json.dumps({key: receipt[key] for key in ("engineering", "cpu_gate", "winning_seeds", "latency")}), flush=True)


if __name__ == "__main__":
    main()
