"""Frozen, offline Phase 47 CPU gate for unified attention decode."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks import phase43_code_repair as release_control
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.kv_cache import CandidateKVCache
from nexus_expanse.verified_search import VerifiedByteSearch, _sample, ungraded_candidate

BASE = "6c96f10c2b60e2b6274ad70eca277f2e473e473c"
SEEDS = tuple(range(5901, 5906))
LIMIT, STRIDE, OVERFLOW = 512, 64, 128
TOLERANCE = 1e-4


def seeded_bytes(generator, length):
    return torch.randint(256, (length,), generator=generator).tolist()


def candidate_parity(model, seed, generator):
    rows = []
    for lanes in (1, 8):
        for length in (1, 257, 511, LIMIT):
            source = model.new_kv_cache(batched=True)
            first = source.rebuild(seeded_bytes(generator, length)).expand(lanes, -1)
            caches = (source.fork_candidates(lanes),
                      CandidateKVCache(source, lanes, LIMIT - length, fast_kv_cache=True))
            samplers = [[None] + [torch.Generator().manual_seed(seed + lane) for lane in range(1, lanes)]
                        for _ in caches]
            logits = [first, first]
            maximum, identical = 0.0, True
            decoded = bytearray()
            for _ in range(16):
                choices = [[_sample(row.double().softmax(-1), 0 if rng is None else 0.7, 0.9, rng)
                            for row, rng in zip(arm, rngs, strict=True)]
                           for arm, rngs in zip(logits, samplers, strict=True)]
                identical &= choices[0] == choices[1]
                decoded.extend(choices[0])
                logits = [cache.append(choices[0]) for cache in caches]
                maximum = max(maximum, float((logits[0] - logits[1]).abs().max()))
            rows.append(dict(lanes=lanes, prompt_length=length, max_logit_diff=maximum,
                             identical_samples=identical, bytes_sha256=sha256(decoded).hexdigest()))
    return rows


def overflow(model, generator):
    source = model.new_kv_cache(batched=True)
    source.rebuild(seeded_bytes(generator, LIMIT))
    observed = [seeded_bytes(generator, 8) for _ in range(OVERFLOW)]

    def cache(fast):
        return CandidateKVCache(source, 8, 0, fast_kv_cache=fast, kv_evict_stride=STRIDE if fast else 1)

    def append_batch(cursor, events):
        for row in events:
            cursor.append(row)

    timings = {False: [], True: []}
    rebuilds = {}
    for fast in timings:
        append_batch(cache(fast), observed[:8])
    for pair in range(3):
        for fast in ((False, True) if pair % 2 == 0 else (True, False)):
            cursor = cache(fast)
            start = perf_counter()
            append_batch(cursor, observed)
            timings[fast].append(perf_counter() - start)
            rebuilds[fast] = cursor.rebuild_count

    maximum = 0.0
    cursor = cache(True)
    expected = [list(source.history) for _ in range(8)]
    for row in observed:
        for window, byte in zip(expected, row, strict=True):
            if len(window) == LIMIT:
                del window[:STRIDE]
            window.append(byte)
        logits = cursor.append(row)
        reference = model.forward_neural(torch.tensor(expected))[0][:, -1]
        maximum = max(maximum, float((logits - reference).abs().max()))
        if cursor.tokens.tolist() != expected:
            raise AssertionError("retained window does not match the byte schedule")
    return dict(split_seconds=timings[False], stride_seconds=timings[True],
                split_rebuilds=rebuilds[False], stride_rebuilds=rebuilds[True],
                speedup=median(timings[False]) / median(timings[True]),
                rebuild_reduction=rebuilds[False] / rebuilds[True], max_logit_diff=maximum)


def prefix_and_int8(seed, generator):
    snapshot = default_model().snapshot(snapshot_quant="int8")
    prefix, replay = {}, []
    for arm, options in (
        ("default", {}),
        ("fp32", dict(fast_kv_cache=True, kv_evict_stride=8)),
        ("bf16", dict(fast_kv_cache=True, kv_evict_stride=8, fast_bf16_decode=True)),
    ):
        engine = VerifiedByteSearch(snapshot, always_wake=True, no_episodic=True, **options)
        if arm != "default":
            maximum, finite = 0.0, True
            for probe in range(20):
                prompt = bytes(seeded_bytes(generator, 28 + probe % 5))
                common = bytes(seeded_bytes(generator, 9))
                suffix = bytes(seeded_bytes(generator, 5))
                a = engine.forecast_trace(prompt, common)
                b = engine.forecast_trace(prompt, common + suffix)[:len(a)]
                maximum = max(maximum, float((a - b).abs().max()))
                finite &= bool(torch.isfinite(a).all() and torch.isfinite(b).all())

                stream = engine._restore().stream
                stream.rebuild(prompt)
                cursors = [stream.fork_candidates(8) for _ in range(2)]
                for step, byte in enumerate(common):
                    same = [byte] + seeded_bytes(generator, 7)
                    other = [byte] + seeded_bytes(generator, 7)
                    # Other lanes are identical for the first half, then differ.
                    left = cursors[0].append(same)
                    right = cursors[1].append(same if step < 4 else other)
                    maximum = max(maximum, float((left[0] - right[0]).abs().max()))
                    finite &= bool(torch.isfinite(left).all() and torch.isfinite(right).all())
            prefix[arm] = dict(probes=20, max_diff=maximum, finite=finite)

        if arm in ("default", "bf16"):
            def run(cursor):
                logits = cursor.forecast_trace(b"raw byte replay", bytes(range(256)))
                result = cursor.run(b"raw byte replay", ungraded_candidate, candidates=8,
                                    max_bytes=16, stop_bytes=b"\0\0", seed=seed)
                proposals = [(candidate.raw, candidate.logprob.hex()) for candidate in result.candidates]
                finite = bool(torch.isfinite(logits).all()) and all(
                    torch.isfinite(torch.tensor(candidate.logprob)) for candidate in result.candidates)
                return logits, proposals, result.donor_forward_calls, finite

            a, b = run(engine), run(VerifiedByteSearch(snapshot, always_wake=True, no_episodic=True, **options))
            replay.append(dict(arm=arm, exact=torch.equal(a[0].view(torch.int64), b[0].view(torch.int64))
                               and a[1] == b[1], alphabet=a[0].shape[-1],
                               donor_forward_calls=a[2] + b[2], finite=a[3] and b[3]))
    return prefix, replay


@torch.inference_mode()
def score(seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = NexusExpanseByteCore(dim=64, n_heads=4, n_layers=2, ffn_mult=2, max_seq_len=LIMIT,
                               dropout=0, enable_skip=True).eval().requires_grad_(False)
    with forbid_donor_forward() as guard:
        fp32 = candidate_parity(model, seed, generator)
        stride = overflow(model, generator)
        prefix, replay = prefix_and_int8(seed, generator)
    engineering = (all(row["max_logit_diff"] <= TOLERANCE for row in fp32)
                   and stride["max_logit_diff"] <= TOLERANCE
                   and all(row["finite"] and row["max_diff"] == 0.0 for row in prefix.values())
                   and all(row["exact"] and row["finite"] and row["alphabet"] == 256
                           and row["donor_forward_calls"] == 0 for row in replay)
                   and guard.donor_forward_calls == 0)
    gate = (engineering and all(row["identical_samples"] for row in fp32)
            and stride["speedup"] >= 2.0 and stride["rebuild_reduction"] >= 10)
    return dict(seed=seed, fp32=fp32, overflow=stride, prefix=prefix, int8=replay,
                donor_forward_calls=guard.donor_forward_calls, engineering=engineering, gate=gate)


def main(baseline, pytest_log):
    git = release_control.git
    commit = git(ROOT, "rev-parse", "HEAD")
    if (git(baseline, "rev-parse", "HEAD") != BASE or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(ROOT, "status", "--porcelain") or git(baseline, "status", "--porcelain")):
        raise SystemExit("expected a clean frozen Phase 47 commit and the clean v3.8.1 comparator")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed in SEEDS:
        row = score(seed)
        rows.append(row)
        print(f"{seed} engineering={row['engineering']} gate={row['gate']}", file=sys.stderr, flush=True)
    prefix = json.loads(subprocess.check_output([sys.executable, "benchmarks/prefix_causality_dev.py"], cwd=ROOT))
    release_control.BASE = BASE
    parity = release_control.parity(baseline)
    print("Running bare offline pytest -q", file=sys.stderr, flush=True)
    env = os.environ | dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with pytest_log.open("wb") as log:
        suite = subprocess.run(["pytest", "-q"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    report = pytest_log.read_bytes()
    engineering = (all(row["engineering"] for row in rows) and not prefix["fails"] and prefix["max_diff"] == 0.0
                   and prefix["seeds"] == 100 and all(row["exact"] for row in parity.values()) and suite.returncode == 0)
    passed = sum(row["gate"] for row in rows)
    print(json.dumps(dict(schema="nexus-phase47-fast-kv-decode-dev-v1", source_sha=commit,
                          source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"), baseline_sha=BASE,
                          device="cpu", torch=str(torch.__version__), seeds=rows, seeds_passed=passed,
                          standalone_prefix=prefix, flag_off=parity,
                          pytest=dict(returncode=suite.returncode, stdout_sha256=sha256(report).hexdigest(),
                                      summary=report.decode(errors="replace").splitlines()[-1]),
                          verdicts=dict(engineering="PASS" if engineering else "FAIL",
                                        scientific_gate="PASS" if engineering and passed == 5 else "NO_GO",
                                        deployment="PENDING_OWNER_AUDIT_AND_RTX_5070_TI")), indent=2,
                     allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--pytest-log", type=Path, required=True)
    args = parser.parse_args()
    main(args.baseline.resolve(), args.pytest_log.resolve())
