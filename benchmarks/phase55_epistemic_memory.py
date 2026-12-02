"""Frozen CPU qualification of deterministic epistemic rules and native invariants."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.prefix_causality_dev import run as prefix_probes
from nexus_expanse import cli
from nexus_expanse.epistemic_memory import EpistemicStore, render_epistemic_context
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch, ungraded_candidate

BASE = "d278f33e1b9b9a936b29dfd06686de3fadc3c3d9"
PROTOCOL = ROOT / "docs/PHASE55_EPISTEMIC_MEMORY_PREREG.md"


def claim(identifier, entity, value, tier=2, *, citation=None, verifier="none", evidence=None):
    row = dict(claim_id=identifier, entity=entity, attribute="result", value=value,
               timestamp="2025-01-01", source_id=identifier, source_tier=tier,
               origin_ref=identifier, cited_origin_id=citation, verifier_type=verifier)
    if evidence is not None:
        row["evidence"] = evidence
    return row


def stream(seed):
    rng = random.Random(seed)
    answer = rng.randrange(15, 50)
    rows, expected = [], {}

    def add(identifier, entity, value, status, tier=2, **extra):
        rows.append(claim(identifier, entity, value, tier, **extra))
        expected[identifier] = status

    add("s", "single", answer, "RUMOR")
    add("community", "cascade", answer, "RUMOR", 3)
    for index in range(10):
        add(f"report{index}", "cascade", answer, "RUMOR",
            citation="community" if index % 2 == 0 else f"report{index - 1}")
    add("quorum1", "corroborated", answer, "VERIFIED")
    add("quorum2", "corroborated", answer, "VERIFIED")
    add("side1", "conflict", answer, "DISPUTED")
    add("side2", "conflict", answer + 1, "DISPUTED")
    add("late_yes", "late", answer, "VERIFIED")
    add("late_no", "late", answer + 1, "REFUTED")
    add("calc_bad", "product", answer * 11 + 1, "REFUTED", 0, verifier="ast_math", evidence=f"{answer}*11")
    add("calc_good", "product", answer * 11, "VERIFIED", 0, verifier="ast_math", evidence=f"{answer}*11")
    add("py_good", "series", sum(range(answer)), "VERIFIED", 0,
        verifier="python_sandbox", evidence=f"def claim_value():\n    return sum(range({answer}))")
    rng.shuffle(rows)
    primary = claim("primary", "late", answer, 1)
    expected["primary"] = "VERIFIED"
    return rows, primary, expected


def seed_run(root, seed, engine, raw):
    rows, primary, expected = stream(seed)
    store = EpistemicStore(root / f"seed-{seed}.sqlite")
    store.ingest(rows)
    old = {row["claim_id"]: row["status"] for row in store.query(entity="late")}
    # Capture the two older claims separately before the conflict and after authoritative resolution.
    lone = EpistemicStore(root / f"seed-{seed}-lone.sqlite")
    lone.ingest([row for row in rows if row["claim_id"] == "late_yes"])
    started_rumor = lone.query()[0]["status"] == "RUMOR"
    lone.ingest([primary])
    promoted = lone.query()[0]["status"] == "VERIFIED"
    store.ingest([primary])
    scored = store.query()
    observed = {row["claim_id"]: row["status"] for row in scored}
    groups = defaultdict(list)
    for row in scored:
        groups[row["entity"]].append(row)
    label = {"VERIFIED": "[VERIFIED]", "DISPUTED": "[DISPUTED]",
             "RUMOR": "[RUMOR — UNCONFIRMED]", "REFUTED": "[REFUTED]"}
    fields = ("claim_id", "entity", "attribute", "value", "source_id", "timestamp", "origin_ref")
    rendered = {}
    for group in groups.values():
        current = None
        for line in render_epistemic_context(group).decode().splitlines():
            if line in label.values():
                current = line
            else:
                row = json.loads(line)
                rendered[row["claim_id"]] = current, row
    attributed = sum(rendered.get(row["claim_id"]) == (label[row["status"]],
                     {key: row[key] for key in fields}) for row in scored)
    false_promotions = sum(row["status"] != "RUMOR" or row["independent_sources"] != 1
                           for row in groups["cascade"])
    prompt = render_epistemic_context(groups["single"])
    options = dict(candidates=1, max_bytes=8, seed=seed)
    first = engine.run(prompt, ungraded_candidate, **options)
    second = VerifiedByteSearch(raw, always_wake=True, no_episodic=True).run(prompt, ungraded_candidate, **options)
    exact = (first.selected.raw, first.selected.logprob) == (second.selected.raw, second.selected.logprob)
    donors = first.donor_forward_calls + second.donor_forward_calls
    correct = sum(observed.get(key) == status for key, status in expected.items())
    passed = (correct == len(expected) == len(observed) == len(rendered) == attributed
              and not false_promotions and exact and donors == 0 and started_rumor and promoted
              and set(old.values()) == {"DISPUTED"})
    return dict(seed=seed, correct=correct, total=len(expected), attributed=attributed,
                cascade_false_promotions=false_promotions, int8_decode_exact=exact,
                donor_forward_calls=donors, passed=passed)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def compatibility(root, release, snapshot):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    script = root / "actions.jsonl"
    script.write_text('{"tool":"finish","args":{"answer":"finished"}}\n', encoding="utf-8")
    commands = [
        ("verify", "--snapshot", snapshot),
        ("agent-run", "--snapshot", snapshot, "--task", "Report product results.", "--workdir", root,
         "--script-jsonl", script),
        ("generate", "--snapshot", snapshot, "--prompt-hex", "0031ff", "--always-wake",
         "--no-episodic", "--max-bytes", "8"),
    ]

    def run(directory, command):
        output = subprocess.check_output([sys.executable, "-m", "nexus_expanse.cli", *map(str, command)],
                                         cwd=directory, env=env)
        # The current commands may emit clock readings; preserve all other fields and their order.
        row = json.loads(output)
        for key in ("wall_ms", "wall_seconds", "latency_ms", "prefill_ms", "ms_per_byte",
                    "bytes_per_second", "git_commit_sha"):
            row.pop(key, None)
        return json.dumps(row, allow_nan=False).encode()

    return {cmd[0]: run(release, cmd) == run(ROOT, cmd) for cmd in commands}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    out, release = args.out.resolve(), args.release.resolve()
    if (git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(release, "rev-parse", "HEAD") != BASE or git(release, "status", "--porcelain")
            or out.is_relative_to(ROOT) or out.exists()):
        parser.error("use a clean frozen Phase 55 commit, a clean release checkout and a new external output")
    binding = dict(source_commit=git(ROOT, "rev-parse", "HEAD"), source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"),
                   release_commit=BASE, prereg_sha256=digest(PROTOCOL))
    atomic(out.with_suffix(".intent.json"), binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = cli.default_model()
    raw = model.snapshot(snapshot_quant="int8")
    restored = NexusExpanseUnified.restore(raw)
    encoded = restored.snapshot(snapshot_quant="int8")
    engine = VerifiedByteSearch(raw, always_wake=True, no_episodic=True)
    prefix = prefix_probes()
    with tempfile.TemporaryDirectory(prefix="phase55-") as directory:
        root = Path(directory)
        snapshot = root / "phase55.pt"
        snapshot.write_bytes(raw)
        flag_off = compatibility(root, release, snapshot)
        results = []
        for seed in range(6701, 6706):
            row = seed_run(root, seed, engine, raw)
            results.append(row)
            print(json.dumps(row), flush=True)
    wins = sum(row["passed"] for row in results)
    exact = encoded == raw
    passed = wins >= 4 and exact and prefix["max_diff"] == 0.0 and all(flag_off.values())
    atomic(out, dict(schema="nexus-phase55-epistemic-dev-v1", **binding, seeds=results, wins=wins,
                     target_seeds=5, minimum_seeds=4, gate="PASS" if passed else "FAIL",
                     controlled_flag_off=flag_off, exact_int8_snapshot_bytes=exact,
                     int8_snapshot_sha256=hashlib.sha256(raw).hexdigest(), standalone_prefix=prefix))


if __name__ == "__main__":
    main()
