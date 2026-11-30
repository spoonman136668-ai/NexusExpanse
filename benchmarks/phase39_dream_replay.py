"""Frozen Phase 39 synthetic replay and native engineering CPU qualification."""
import argparse
from contextlib import redirect_stdout
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

from benchmarks import gate17_gpu_scaling_harness as scaling, phase38_process_verification as prior
from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase34_bounded_agentic_runtime import prefix_check, write_jsonl
from benchmarks.phase39_replay_fixtures import histories
from nexus_expanse import cli, dream_replay as replay
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.unified import NexusExpanseUnified

BASE = "e41639a2822961a3d417f062747e9cd4bc4a3f49"
SEEDS = range(5001, 5006)
PROTOCOL = ROOT / "docs/PHASE39_DREAM_REPLAY_PREREG.md"
FIXTURES = ROOT / "benchmarks/phase39_replay_fixtures.py"


def invoke(*argv, fixed_clock=False):
    out = io.StringIO()
    if fixed_clock:
        clock = itertools.count()
        with redirect_stdout(out), patch("time.perf_counter", side_effect=lambda: float(next(clock))):
            cli.main(list(map(str, argv)))
    else:
        with redirect_stdout(out):
            cli.main(list(map(str, argv)))
    return out.getvalue().encode("utf-8")


def check(directory, seed, baseline, source, *, objective="efficiency", histories_fn=histories,
          check_flag_off=None):
    directory.mkdir()
    torch.manual_seed(seed)
    core = scaling.model_for(scaling.Geometry(seed, 32, 32, 1, 1, 1, 1),
                             "causal_attention_monarch", torch.device("cpu"))
    model = scaling.build_unified(core, {scaling.STREAM: b"Arithmetic and functions.\n" * 8})
    raw = model.snapshot(snapshot_quant="int8")
    snapshot, restored = directory / "native.pt", directory / "restored.pt"
    snapshot.write_bytes(raw)
    log, policy, repeat = (directory / name for name in ("synthetic.jsonl", "policy.json", "repeat.json"))
    rows = histories_fn(seed, source, replay.sha(raw))
    log.write_bytes(b"".join(replay.canonical(row) + b"\n" for row in rows))
    options = ("--objective", "efficiency") if objective == "efficiency" else ()
    first = invoke("dream-replay", "--replay-log", log, "--out-policy", policy, "--seed", seed, *options)
    second = invoke("dream-replay", "--replay-log", log, "--out-policy", repeat, "--seed", seed, *options)
    artifact, policy_sha = replay.load_policy(policy)
    training, heldout = artifact["train"], artifact["heldout"]
    d, p = heldout["default"], heldout["policy"]
    win = (p["passed"] * d["decoded_bytes"] > d["passed"] * p["decoded_bytes"]
           or (p["passed"] > d["passed"] and p["decoded_bytes"] <= d["decoded_bytes"]))
    provenance = (artifact["replay_sha256"] == digest(log)
                  and artifact["optimizer_source_sha"] == source
                  and artifact["trace_source_sha"] == source
                  and artifact["split"]["train_count"] == 72 and artifact["split"]["heldout_count"] == 48
                  and first == second and policy.read_bytes() == repeat.read_bytes())
    # Holdout label permutation is a negative control, not a new policy search for promotion.
    groups = replay._groups(rows)
    _, heldout_ids = replay.split_ids(groups, seed)
    changed = json.loads(replay.canonical(rows))
    for row in changed:
        if row["task_id"] in heldout_ids:
            for c in row["candidates"]:
                c["passed"] = not c["passed"]
    negative = replay.optimize(changed, replay_sha256=replay.sha(replay.canonical(changed)),
                               optimizer_source_sha=source, seed=seed, objective=objective)
    isolated = negative["config"] == artifact["config"] and negative["train"] == training

    ladder, live, actual_log = (directory / name for name in ("ladder.jsonl", "live.jsonl", "native.jsonl"))
    write_jsonl(ladder, [
        dict(suite="gsm8k", id="gsm", prompt="1+2=", answer=3, max_bytes=4),
        dict(suite="math500", id="math", prompt="2+3=", answer=5, max_bytes=4),
        dict(suite="humaneval", id="code", prompt="def f(x):", tests=[dict(args=[1], expected=2)], max_bytes=16),
    ])
    write_jsonl(live, [dict(question_id="arithmetic", category="math", turns=["1+2="], max_bytes=4)])
    common = ("--always-wake", "--no-episodic")
    policy_opts = ("--search-policy", policy, "--allow-synthetic-policy", *common)
    with forbid_donor_forward() as guard:
        restored.write_bytes(NexusExpanseUnified.restore(raw).snapshot(snapshot_quant="int8"))
        prefix = prefix_check(raw, seed)
        ladder_args = ("--tasks-jsonl", ladder, *policy_opts)
        a = invoke("eval-ladder", "--snapshot", snapshot, *ladder_args, fixed_clock=True)
        b = invoke("eval-ladder", "--snapshot", snapshot, *ladder_args, fixed_clock=True)
        c = invoke("eval-ladder", "--snapshot", restored, *ladder_args, fixed_clock=True)
        lr = json.loads(a)
        live_report = json.loads(invoke("eval-livebench", "--snapshot", snapshot, "--tasks-jsonl", live,
                                        "--max-bytes", 4, *policy_opts))
        search_report = json.loads(invoke("search-verified", "--snapshot", snapshot, "--prompt-text", "3+4=",
                                          "--verifier", "arithmetic", "--max-bytes", 4, *policy_opts))
        logged_ladder = json.loads(invoke("eval-ladder", "--snapshot", snapshot, "--tasks-jsonl", ladder,
                                           "--candidates", 2, "--replay-log", actual_log, *common))
        logged_search = json.loads(invoke("search-verified", "--snapshot", snapshot, "--prompt-text", "3+4=",
                                           "--verifier", "arithmetic", "--max-bytes", 4, "--candidates", 2,
                                           "--replay-log", actual_log, *common))
        observed, actual_sha = replay.read_log(actual_log)
        reports = (lr, live_report, search_report, logged_ladder, logged_search)
        logged = (len(observed) == 4 and all(row["trace_kind"] == "native"
                  and row["source_sha"] == source and row["snapshot_sha256"] == replay.sha(raw)
                  and len(row["candidates"]) == 2 for row in observed)
                  and sum(c["bytes"] for row in observed[:3] for c in row["candidates"]) == logged_ladder["decoded_bytes"])
        applied = all(report["search_policy_sha256"] == policy_sha for report in reports[:3])
        if check_flag_off is None:
            check_flag_off = seed == SEEDS.start
        with patch.object(prior, "BASE", BASE):
            legacy = prior.parity(directory, baseline, snapshot) if check_flag_off else None
    extra = _staged_receipt(directory, rows, snapshot, policy, artifact) if "waves" in artifact["config"] else {}
    return dict(seed=seed, config=artifact["config"], train=training, heldout=heldout, **extra,
                efficiency_win=win, provenance=provenance, heldout_label_isolation=isolated,
                policy_sha256=policy_sha, replay_sha256=digest(log), native_replay_sha256=actual_sha,
                native_log_valid=logged, policy_applied=applied, policy_replay_exact=a == b == c,
                exact_int8=raw == restored.read_bytes(), prefix=prefix, legacy=legacy,
                donor_forward_calls=guard.donor_forward_calls + sum(report["donor_forward_calls"] for report in reports))


def _staged_receipt(directory, rows, snapshot, policy, artifact):
    """Compare a staged CLI draw with the same complete native serial stream."""
    from nexus_expanse import staged_replay

    config = artifact["config"]
    log = directory / "full-native.jsonl"
    common = ("--snapshot", snapshot, "--prompt-text", "3+4=", "--verifier", "arithmetic",
              "--max-bytes", 4, "--no-episodic", "--always-wake", "--seed", artifact["seed"], "--process-verify")
    full = json.loads(invoke("search-verified", *common, "--replay-log", log,
                             "--candidates", config["K"], "--temperature", config["temperature"],
                             "--top-p", config["top_p"]))
    live = json.loads(invoke("search-verified", *common, "--search-policy", policy, "--allow-synthetic-policy"))
    trace, = replay.read_log(log)[0]
    candidates = trace["candidates"]
    index, drawn = staged_replay.replay(candidates, config)
    decoded_bytes = sum(c["bytes"] for c in candidates[:drawn])
    proposal_sha = replay.sha(replay.canonical([(c["raw_sha256"], c["logprob"]) for c in candidates[:drawn]]))
    expected = dict(mode=trace["mode"], drawn=drawn, decoded_bytes=decoded_bytes, proposal_sha256=proposal_sha)
    reference = replay._groups(rows)
    train, heldout = replay.split_ids(reference, artifact["seed"])
    return dict(staged_simulation_exact=(live["staged_replay"] == expected
                                        and replay.sha(bytes.fromhex(live["selected_hex"])) == candidates[index]["raw_sha256"]
                                        and live["selected_logprob"] == candidates[index]["logprob"]
                                        and live["verified"] == candidates[index]["passed"]
                                        and full["donor_forward_calls"] == live["donor_forward_calls"] == 0),
                historical_default=dict(train=replay._stats(reference, train), heldout=replay._stats(reference, heldout)),
                runnable_baseline_in_grid=artifact["train"]["policy"]["passed"] >= artifact["train"]["default"]["passed"])


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline, out = args.baseline.resolve(), args.out.resolve()
    log, intent = out.with_suffix(".pytest.log"), out.with_suffix(".intent.json")
    source = git(ROOT, "rev-parse", "HEAD")
    if (out.is_relative_to(ROOT) or out.is_relative_to(baseline)
            or any(p.exists() for p in (out, log, intent))
            or git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(ROOT, "rev-parse", "v3.4.0^{commit}") != BASE
            or git(baseline, "rev-parse", "HEAD") != BASE or git(baseline, "status", "--porcelain")):
        parser.error("require clean frozen direct child, exact v3.4.0 tag/baseline, fresh external output")
    binding = dict(source_sha=source, baseline_sha=BASE, tree_sha=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   protocol_sha256=digest(PROTOCOL), fixture_sha256=digest(FIXTURES),
                   benchmark_sha256=digest(Path(__file__)), torch=str(torch.__version__))
    atomic(intent, dict(binding=binding, seeds=list(SEEDS)))
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = []
    with tempfile.TemporaryDirectory(prefix="phase39-") as tmp, log.open("xb") as output:
        tests = subprocess.Popen(["pytest", "-q"], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        for seed in SEEDS:
            try:
                row = check(Path(tmp) / str(seed), seed, baseline, source)
            except (Exception, SystemExit) as exc:
                row = dict(seed=seed, error=f"{type(exc).__name__}: {exc}")
            results.append(row)
            print(seed, {k: row.get(k) for k in ("error", "efficiency_win", "policy_replay_exact")}, flush=True)
        code = tests.wait()
    prefix = subprocess.run([sys.executable, str(ROOT / "benchmarks/prefix_causality_dev.py")], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    try:
        standalone = json.loads(prefix.stdout)
    except ValueError:
        standalone = dict(error="prefix benchmark returned no valid JSON")
    summary = log.read_text(encoding="utf-8").strip().splitlines()[-1]
    frozen = source == git(ROOT, "rev-parse", "HEAD") and not git(ROOT, "status", "--porcelain")
    engineering = frozen and code == 0 and prefix.returncode == 0 and standalone.get("seeds") == 100 \
        and standalone.get("source_sha") == source and standalone.get("fails") == [] and all(
        "error" not in row and all(row[k] for k in ("provenance", "heldout_label_isolation", "native_log_valid",
                                                   "policy_applied", "policy_replay_exact", "exact_int8"))
        and row["prefix"]["max_diff"] == 0.0 and row["prefix"]["probes"] == 20
        and row["donor_forward_calls"] == 0
        and (row["legacy"] is None or all(item["exact"] and item["donor_forward_calls"] == 0
                                         for item in row["legacy"].values()))
        for row in results)
    wins = sum(row.get("efficiency_win", False) for row in results)
    verdict = "PASS" if engineering and wins >= 4 else "FAIL"
    atomic(out, dict(verdict=verdict, engineering="PASS" if engineering else "FAIL", binding=binding,
                     frozen_source_verified=frozen, policy_win_seeds=wins, seeds=results,
                     standalone_prefix=standalone,
                     pytest=dict(command="pytest -q", exit_code=code, summary=summary, stdout_sha256=digest(log))))
    print(verdict, summary, flush=True)
    return int(verdict != "PASS")


if __name__ == "__main__":
    sys.exit(main())
