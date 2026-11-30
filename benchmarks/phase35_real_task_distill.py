"""Frozen CPU qualification of split yield and verified real-task trace packing."""

import argparse
from contextlib import redirect_stdout
from fractions import Fraction
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase34_bounded_agentic_runtime import prefix_check, write_jsonl
from nexus_expanse import cli
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch

BASE = "36f09b33ac0e749f2dea512990c78f4e7e3d84e1"
PREREG = "docs/PHASE35_REAL_TASK_STAR_AND_HIGH_YIELD_DISTILL_PREREG.md"
SEEDS = range(4601, 4606)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def shared(raw, references):
    blocked = {ref[i:i + 32] for ref in references for i in range(len(ref) - 31)}
    return len({raw[i:i + 32] for i in range(len(raw) - 31) if raw[i:i + 32] in blocked})


def pack_fixtures(directory, seed):
    rng = random.Random(seed)
    left = f"Reserved ladder reference {rng.randbytes(24).hex()}\ntail"
    right = f"Reserved LiveBench passage {rng.randbytes(24).hex()}\nend"
    ladder, live, union, source = (directory / name for name in
                                  ("ladder.jsonl", "live.jsonl", "union.jsonl", "source.jsonl"))
    write_jsonl(ladder, [dict(suite="gsm8k", prompt="Private ladder prompt", solution=left)])
    write_jsonl(live, [dict(turns=[right], ground_truth=7)])
    union.write_bytes(ladder.read_bytes() + live.read_bytes())
    rows = [dict(prompt=left, answer=1), dict(prompt="Unrelated prompt", answer=right)]
    for i in range(2_200):
        # Some source records share a long template. Retain it on at most one side.
        boilerplate = "Use the following recurring instructions to compute the result. " if i % 4 == 0 else ""
        rows.append(dict(prompt=boilerplate + rng.randbytes(40).hex(),
                         reasoning=rng.randbytes(180).hex(), answer=i))
    rows.append(rows[-1])
    write_jsonl(source, rows)
    return source, ladder, live, union, (left.encode(), right.encode())


def run_packer(root, directory, source, seed, size, *options):
    result = subprocess.check_output([sys.executable, "scripts/prepare_distill_corpus.py",
                                      "--out-dir", str(directory), "--input-jsonl", str(source),
                                      "--seed", str(seed), "--size-mb", size, *map(str, options)], cwd=root)
    manifest = json.loads(result)
    if manifest != json.loads((directory / "distill_manifest.json").read_bytes()):
        raise ValueError("packer stdout and manifest disagree")
    return manifest, result


def pack_check(directory, seed, baseline):
    source, ladder, live, union, fields = pack_fixtures(directory, seed)
    arms = {}
    for label, root, options in (
        ("base", baseline, ("--exclude-jsonl", union)),
        ("capped", ROOT, ("--eval-cap-mb", "0.032", "--max-rows", "2203",
                          "--exclude-jsonl", ladder, "--exclude-jsonl", live)),
    ):
        out = directory / label
        manifest, _ = run_packer(root, out, source, seed, "0.8", *options)
        train, evaluation = ((out / f"stream-{name}.bin").read_bytes() for name in ("train", "eval"))
        refs = ((ladder.read_bytes(), fields[0]), (live.read_bytes(), fields[1]))
        arms[label] = dict(
            train_bytes=len(train), eval_bytes=len(evaluation),
            ratio=str(Fraction(len(train), len(evaluation))), train_eval_windows=shared(train, (evaluation,)),
            excluded_windows={name: [shared(raw, ref) for ref in refs]
                              for name, raw in (("train", train), ("eval", evaluation))},
            files_verified=all(manifest["files"][f"stream-{name}.bin"]["sha256"] == sha(raw)
                               and manifest["files"][f"stream-{name}.bin"]["bytes"] == len(raw)
                               for name, raw in (("train", train), ("eval", evaluation))),
            donor_forward_calls=manifest["donor_forward_calls"], manifest=manifest,
        )
    base, capped = arms["base"], arms["capped"]
    improvement = Fraction(capped["ratio"]) / Fraction(base["ratio"])
    arms["ratio_gain"] = str(improvement)
    arms["pass"] = (
        improvement >= 4 and 0 < capped["eval_bytes"] <= 32_000
        and capped["train_bytes"] > base["train_bytes"]
        and capped["manifest"]["exclusion"] == dict(
            sha256=sha(bytes.fromhex(digest(ladder)) + bytes.fromhex(digest(live))), rows=2)
        and all(arm["files_verified"] and arm["manifest"]["schema"] == "nexus-distill-corpus-v1"
                and arm["manifest"]["source"]["rows_scanned"] == 2_203
                and arm["manifest"]["rejected"]["contaminated"] == 2
                and arm["manifest"]["rejected"]["duplicate"] == 1
                and arm["train_eval_windows"] == 0 and arm["donor_forward_calls"] == 0
                and not any(n for counts in arm["excluded_windows"].values() for n in counts)
                for arm in (base, capped))
    )
    return arms


def harvest_fixtures(directory, seed):
    rng = random.Random(seed)
    value = rng.randrange(10, 70)
    private = f"Reserved evaluation evidence:\n{rng.randbytes(40).hex()}".encode()
    gsm = f"[{seed}/market] Seven stalls each sell {value} baskets. How many baskets sell in total?\n"
    math = f"[{seed}/math] Reduce {value}/{3 * value} to lowest terms.\n"
    code = f"# [{seed}/code] Add {value} to the argument.\ndef f(x):\n    "
    live = f"[{seed}/contest] Find the integer {value} plus 8.\n"
    tasks = [
        dict(suite="gsm8k", id="market", prompt=gsm, answer=str(7 * value)),
        dict(suite="math500", id="fraction", prompt=math, answer=r"\frac{1}{3}"),
        dict(suite="humaneval", id="function", prompt=code,
             tests=[dict(args=[-1], expected=value - 1), dict(args=[7], expected=7 + value)]),
        dict(suite="livebench", id="contest", category="math", turns=[live], task="aime",
             ground_truth=value + 8, livebench_release_date="2025-04-25"),
    ]
    proposals = (
        (f"<think>Use seven groups.\nMultiply.</think>\n#### {7 * value}\n".encode(),
         f"\n\n<think>Use the product.</think>\n{7 * value}\n\n".encode(),
         f"<think>Subtract the stall count.</think>\n{value - 7}\n".encode()),
        (rb"<think>Cancel the common factor.</think>\boxed{1/3}",
         b"<think>" + private + rb"</think>\boxed{1/3}", rb"<think>Invert the ratio.</think>\boxed{3/1}"),
        (f"return x + {value}\n".encode(), f"return {value} + x\n".encode(), b"return 0\n"),
        (f"<think>Add eight.</think>\n\\boxed{{{value + 8}}}\n".encode(),
         f"<think>Unclosed work\n{value + 8}".encode(), f"{value + 7}\n".encode()),
    )
    prompts = [text.encode() for text in (gsm, math, code, live)]
    traces = [[prompt + proposal + b"\n\n" for proposal in choices]
              for prompt, choices in zip(prompts, proposals, strict=True)]
    boundary = traces[0][0][-16:] + traces[0][1][:16]
    task_path, exclusion = (directory / name for name in ("tasks.jsonl", "holdout.jsonl"))
    write_jsonl(task_path, tasks + [
        dict(suite="livebench", id="uncovered", category="math", turns=["Uncovered official task"],
             task="unknown", ground_truth=17, livebench_release_date="2025-04-25"),
    ])
    write_jsonl(exclusion, [dict(prompt="Held-out prompt", answer=private.decode(), solution=boundary.decode())])
    return task_path, exclusion, prompts, proposals, traces, (private, boundary)


def harvest_check(directory, seed, snapshot):
    tasks, exclusion, prompts, proposals, traces, held = harvest_fixtures(directory, seed)
    valid = {(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0)}
    excluded = {(0, 1), (1, 1)}
    ids = ("market", "fraction", "function", "contest")

    def propose(_engine, prompt, limit, _stop, _temperature, _top_p, generator, *, allow_think):
        row = prompts.index(prompt)
        index = 0 if generator is None else generator.initial_seed() - seed - 64 * row
        proposal = proposals[row][index]
        if not allow_think or len(proposal) > limit:
            raise ValueError("wrong CLI decode options for scripted fixture")
        return proposal, -float(3 - index)

    arms = {}
    for name, options in (("unfiltered", ()), ("filtered", ("--exclude-jsonl", exclusion))):
        out, audit = directory / f"{name}.bin", directory / f"{name}.jsonl"
        args = ("harvest-verified", "--snapshot", snapshot, "--device", "cpu", "--seed", seed,
                "--tasks-jsonl", tasks, "--candidates", 3, "--out-train-bin", out, "--out-jsonl", audit, *options)
        stdout = io.StringIO()
        with patch.object(VerifiedByteSearch, "_proposal", propose), redirect_stdout(stdout):
            cli.main(list(map(str, args)))
        report = json.loads(stdout.getvalue())
        audit_rows = [json.loads(line) for line in audit.read_bytes().splitlines()]
        keys = [(ids.index(row["question_id"]), row["candidate"]) for row in audit_rows]
        raw = out.read_bytes()
        eligible = valid - excluded if options else valid
        actual = set(keys)
        arms[name] = dict(
            passing_harvested=len(eligible & actual), passing_eligible=len(eligible),
            failing_rejected=12 - len(valid) - len(actual - valid), failing_total=12 - len(valid),
            excluded_harvested=len(excluded & actual), excluded_reported=report.get("excluded"),
            shared_windows=shared(raw, (*held, exclusion.read_bytes())), output_sha256=sha(raw),
            accepted=report["accepted"], rejected=report["rejected"], donor_forward_calls=report["donor_forward_calls"],
            counts=report["counts"], unsupported=report["unsupported"],
            exact=keys == sorted(eligible) and raw == b"".join(traces[row][k] for row, k in keys)
            and all(row["output_sha256"] == sha(raw)
                    and sha(raw[row["offset"]:row["offset"] + row["length"]]) == row["trace_sha256"]
                    for row in audit_rows)
            and report["tasks_sha256"] == digest(tasks) and report["output_sha256"] == sha(raw)
            and report["accepted"] == len(eligible) and report["rejected"] == 12 - len(eligible)
            and len(report["unsupported"]) == 1 and report["unsupported"][0]["id"] == "uncovered",
        )
    filtered = arms["filtered"]
    arms["pass"] = (
        all(arm["exact"] and arm["passing_harvested"] == arm["passing_eligible"]
            and arm["failing_rejected"] == arm["failing_total"] and arm["donor_forward_calls"] == 0
            for arm in arms.values())
        and arms["unfiltered"]["shared_windows"] > 0 and filtered["shared_windows"] == 0
        and filtered["excluded_harvested"] == 0 and filtered["excluded_reported"] == len(excluded)
    )
    return arms


def runtime_check(directory, seed):
    geometry = scaling.Geometry(seed, 32, 32, 1, 1, 1, 1)
    core = scaling.model_for(geometry, "causal_attention_monarch", torch.device("cpu"))
    model = scaling.build_unified(core, {scaling.STREAM: b"Offline verification\n" * 8})
    raw, exact = cli.snapshot_checks(model, snapshot_quant="int8")
    restored = NexusExpanseUnified.restore(raw).snapshot(snapshot_quant="int8")
    prefix = prefix_check(raw, seed)
    snapshot = directory / "native.pt"
    snapshot.write_bytes(raw)
    return dict(prefix=prefix, int8=exact, archive_byte_exact=(raw == restored),
                snapshot_sha256=sha(raw), pass_=prefix["max_diff"] == 0.0 and exact["exact_state"]
                and exact["round_trip_probabilities"] == 0.0 and not any(exact["parity"].values()))


def legacy_check(directory, baseline, snapshot):
    tasks = directory / "legacy.jsonl"
    write_jsonl(tasks, [dict(question_id="math", category="math", turns=["1+2="])])
    source, _, _, union, _ = pack_fixtures(directory, 4601)
    results = {}
    program = ("import sys; from unittest.mock import patch; from nexus_expanse import cli\n"
               "with patch('time.perf_counter', return_value=1.0): cli.main(sys.argv[1:])")
    for mode, args in (("builtin", ("--builtin-train-suite",)), ("legacy_jsonl", ("--tasks-jsonl", tasks))):
        arms = []
        for label, root in (("base", baseline), ("current", ROOT)):
            payload = directory / f"{mode}-{label}.bin"
            audit = payload.with_suffix(".jsonl")
            argv = ("harvest-verified", "--snapshot", snapshot, "--candidates", 1, "--max-bytes", 1,
                    "--no-episodic", "--always-wake", "--out-bin", payload, "--out-jsonl", audit, *args)
            report = subprocess.check_output([sys.executable, "-c", program, *map(str, argv)], cwd=root)
            arms.append((report, payload.read_bytes(), audit.read_bytes()))
        results[mode] = dict(exact=arms[0] == arms[1], stdout_sha256=sha(arms[1][0]),
                             payload_sha256=sha(arms[1][1]), audit_sha256=sha(arms[1][2]),
                             donor_forward_calls=json.loads(arms[1][0])["donor_forward_calls"])
    arms = []
    for label, root in (("base", baseline), ("current", ROOT)):
        out = directory / f"default-{label}"
        _, stdout = run_packer(root, out, source, 4601, "0.025", "--exclude-jsonl", union)
        arms.append((stdout, *(p.read_bytes() for p in sorted(out.iterdir()))))
    results["default_packer"] = dict(exact=arms[0] == arms[1], stdout_sha256=sha(arms[1][0]),
                                     donor_forward_calls=json.loads(arms[1][0])["donor_forward_calls"])
    results["pass"] = all(result["exact"] and result["donor_forward_calls"] == 0 for result in results.values())
    return results


def measure(check, *args):
    try:
        return check(*args)
    except (Exception, SystemExit) as exc:
        return {"pass": False, "error": f"{type(exc).__name__}: {exc}"}


def seed_check(directory, seed, baseline):
    directory.mkdir()
    packing = measure(pack_check, directory, seed, baseline)
    try:
        with forbid_donor_forward() as guard:
            runtime = measure(runtime_check, directory, seed)
            harvest = measure(harvest_check, directory, seed, directory / "native.pt") if "error" not in runtime else {
                "pass": False, "error": "native snapshot unavailable"
            }
    except RuntimeError:
        if not guard.donor_forward_calls:
            raise
    return dict(seed=seed, packing=packing, harvest=harvest, runtime=runtime,
                guarded_donor_forward_calls=guard.donor_forward_calls,
                pass_=packing["pass"] and harvest["pass"] and runtime.get("pass_", False)
                and guard.donor_forward_calls == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out, baseline = args.out.resolve(), args.baseline.resolve()

    def git(root, *argv):
        return subprocess.check_output(["git", *argv], cwd=root, text=True).strip()

    source = git(ROOT, "rev-parse", "HEAD")
    intent = out.with_suffix(".intent.json")
    if (out.is_relative_to(ROOT) or out.exists() or intent.exists()
            or git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(baseline, "rev-parse", "HEAD") != BASE or git(baseline, "status", "--porcelain")):
        parser.error("run the clean frozen direct child and clean v3.0.1 baseline with a fresh external output")
    binding = dict(source_sha=source, baseline_sha=BASE, prereg_sha256=digest(ROOT / PREREG),
                   benchmark_sha256=digest(Path(__file__)), python=platform.python_version(),
                   platform=platform.platform(), torch=str(torch.__version__), numpy=version("numpy"),
                   pytest=version("pytest"))
    atomic(intent, dict(binding=binding, seeds=list(SEEDS)))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="phase35-") as tmp:
        root = Path(tmp)
        seeds = []
        for seed in SEEDS:
            result = measure(seed_check, root / str(seed), seed, baseline)
            seeds.append({"seed": seed, **result})
            print(f"seed {seed} {'PASS' if result.get('pass_') else 'FAIL'}", flush=True)
        legacy = root / "legacy"
        legacy.mkdir()
        parity = measure(legacy_check, legacy, baseline, root / str(SEEDS[0]) / "native.pt")
    pytest_run = subprocess.run(["pytest", "-q"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = out.with_suffix(".pytest.log")
    log.write_bytes(pytest_run.stdout)
    summary = pytest_run.stdout.decode(errors="replace").strip().splitlines()[-1:]
    pytest_result = dict(command="pytest -q", exit_code=pytest_run.returncode,
                         summary=summary[0] if summary else "", stdout_sha256=digest(log))
    frozen = git(ROOT, "rev-parse", "HEAD") == source and not git(ROOT, "status", "--porcelain")
    verdict = "PASS" if (all(row.get("pass_") for row in seeds) and parity["pass"]
                         and pytest_run.returncode == 0 and frozen) else "FAIL"
    atomic(out, dict(verdict=verdict, binding=binding, seeds=seeds, legacy_parity=parity,
                     pytest=pytest_result, frozen_source_verified=frozen))
    print(f"{verdict} {pytest_result['summary']}", flush=True)
    return int(verdict != "PASS")


if __name__ == "__main__":
    sys.exit(main())
