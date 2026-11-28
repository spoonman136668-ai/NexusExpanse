"""Frozen offline engineering verification of the Phase 25 JSONL and distillation paths."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import random
import sys
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate17_gpu_scaling_harness import git
from benchmarks.gate_custody import peak_rss
from benchmarks.phase13_warmstart_train import cli
from benchmarks.phase21_livebench_scoreboard import prefix_probe
from benchmarks.phase23_snapshot_finetune import exact_snapshot
from nexus_expanse.livebench_eval import CATEGORIES, load_tasks_jsonl
from nexus_expanse.verified_search import VerifiedByteSearch
from scripts.fetch_livebench_jsonl import write_export
from scripts.prepare_distill_corpus import prepare

BASE = "beba8ba07ae27692c228b70e877e529c3ad2ec9b"
PREREG = "docs/PHASE25_OFFICIAL_LIVEBENCH_PREREG.md"
RELEASE = "2025-04-25"
CONTAMINATED_PROMPT = "Determine the exact number of opaque turquoise counters in the sealed box."
CONTAMINATED_ANSWER = "The reference solution contains a uniquely named vermilion semaphore."
OVERLAP = dict(train_eval=0, train_excluded=0, eval_excluded=0)


def fixtures():
    """Handwritten fixtures reflecting Hub fields and safe native extensions."""
    def row(key, category, task, prompt, **fields):
        return dict(question_id=key, category=category, task=task, turns=[prompt],
                    livebench_release_date=datetime(2025, 4, 25), livebench_removal_date="", **fields)

    sources = {
        "math": [
            row(1, "math", "math_comp", CONTAMINATED_PROMPT, subtask="aime_2025", ground_truth="048"),
            row("proof", "math", "olympiad", "Reorder the proof.", subtask="imo", ground_truth="1,3,2"),
        ],
        "coding": [
            row("safe-code", "coding", "code_generation", "def f(x):\n    ",
                tests=[dict(args=[2], expected=3), dict(args=[-4], expected=-3)]),
            row("opaque-code", "coding", "LCB_generation", "Read stdin and print the result.",
                public_test_cases='[{"input":"1","output":"1"}]',
                private_test_cases="opaque payload", solution=CONTAMINATED_ANSWER),
        ],
        "reasoning": [
            row("spatial", "reasoning", "spatial", "How many angles survive?", ground_truth="3"),
            row("lies", "reasoning", "web_of_lies_v2", "Name the truth values in order.",
                ground_truth="yes, no, unknown"),
            row("zebra", "reasoning", "zebra_puzzle", "Solve the zebra puzzle.", ground_truth="A, B, C"),
        ],
        "data_analysis": [
            row("cta", "data_analysis", "cta", "What is the column label?", ground_truth="record_id"),
            row("table", "data_analysis", "tablereformat", "Source Format: csv\nTarget Format: jsonl",
                ground_truth='{"fruit":"pear","count":2}\n{"fruit":"apple","count":4}'),
            row("join", "data_analysis", "tablejoin", "Join the two tables.", ground_truth="id"),
        ],
        "instruction_following": [
            row("constraints", "instruction_following", "paraphrase", "Write two bulleted paragraphs.",
                instruction_id_list=["length_constraints:number_words", "keywords:existence",
                                     "keywords:frequency", "length_constraints:number_paragraphs",
                                     "detectable_format:number_bullet_lists", "keywords:forbidden_words"],
                kwargs=[dict(num_words=4, relation="at least", num_bullets=None), dict(keywords=["cedar"]),
                        dict(keyword="cedar", frequency=2, relation="at least"), dict(num_paragraphs=2),
                        dict(num_bullets=2), dict(forbidden_words=["larch"])]),
            row("future-instruction", "instruction_following", "story_generation", "Write a story.",
                instruction_id_list=["detectable_format:json_format"], kwargs=[{}]),
        ],
    }
    valid = {
        "1": b"<think>checking\n\nwork</think>\r\nFinal answer: \\boxed{48}\n",
        "safe-code": b"<think>use a pure return expression</think>\nreturn x+1\n",
        "spatial": b"Work above\nFinal answer: $\\boxed{3}$\n",
        "lies": b"Answer: YES, NO, UNKNOWN",
        "cta": b"<think>inspect the columns</think>\n\\boxed{\\text{record_id}}",
        "table": b'Final answer:\n```jsonl\n{"fruit":"pear","count":2}\n{"fruit":"apple","count":4}\n```',
        "constraints": b"- Cedar stands tall\n***\n- CEDAR grows well",
    }
    invalid = {
        "1": b"48\nFinal answer: 49",
        "safe-code": b"return x-1",
        "spatial": b"\\boxed{4}",
        "lies": b"yes, unknown, no",
        "cta": b"record_ids",
        "table": b'{"fruit":"pear","count":"2"}\n{"fruit":"apple","count":4}',
        "constraints": b"- Cedar and larch\n***\n- CEDAR grows well",
    }
    return sources, valid, invalid


def distill_fixture(path):
    rng = random.Random(2501)
    rows = [dict(prompt=f"Explain this byte pattern {rng.randbytes(24).hex()}.",
                 reasoning=f"Trace the transformation of {rng.randbytes(24).hex()}." if i % 2 else None,
                 answer=f"The output bytes are {rng.randbytes(24).hex()}.") for i in range(18)]
    rows += [dict(prompt=CONTAMINATED_PROMPT, answer="Injected question."),
             dict(prompt="Test exclusion of the published solution.", answer=CONTAMINATED_ANSWER)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def check_adapters(path):
    sources, valid, invalid = fixtures()
    manifest = write_export(path, sources, release=RELEASE)
    suite = load_tasks_jsonl(path, allow_think=True)
    results = {}
    for task in suite.tasks:
        unclosed = b"<think>stray\n" + valid[task.id].rsplit(b"\n", 1)[0]
        # Use an unclosed prefix with no matching close, even for a tagged positive fixture.
        unclosed = unclosed.replace(b"</think>", b"")
        results[task.id] = dict(category=task.category, positive=task.verify(valid[task.id])._asdict(),
                                negative=task.verify(invalid[task.id])._asdict(),
                                unclosed=task.verify(unclosed)._asdict())
    return manifest, suite, results


def run(root):
    questions, input_file = root / "livebench.jsonl", root / "candidates.jsonl"
    manifest, suite, checks = check_adapters(questions)
    distill_fixture(input_file)
    pack = root / "pack"
    packed = prepare(pack, input_jsonl=input_file, exclude_jsonl=questions, size_bytes=12_000, seed=2501)
    initial, snapshot = root / "base.pt", root / "trained.pt"
    base = cli("verify", "--save-snapshot", initial)
    export = cli("train", "--init-snapshot", initial, "--train-file", pack / "stream-train.bin",
                 "--eval-file", pack / "stream-eval.bin", "--directory", root / "train",
                 "--device", "cpu", "--epochs", 1, "--steps-per-epoch", 2,
                 "--batch-per-domain", 1, "--eval-blocks", 1, "--seed", 2501,
                 "--save-snapshot", snapshot, "--snapshot-quant", "int8")
    training = json.loads((root / "train/gate17.json").read_bytes())
    report = cli("eval-livebench", "--snapshot", snapshot, "--snapshot-sha256", export["snapshot_sha256"],
                 "--tasks-jsonl", questions, "--device", "cpu", "--allow-think", "--always-wake",
                 "--no-episodic", "--candidates", 1, "--max-bytes", 16)
    engine = VerifiedByteSearch(snapshot.read_bytes(), expected_sha256=export["snapshot_sha256"],
                                always_wake=True, no_episodic=True)
    prefix = prefix_probe(engine, suite.tasks[0])
    calls = sum(r["donor_forward_calls"] for r in (packed, base, export, report, training["fresh_evaluation"]))
    qualified = (
        manifest["rows"] == 12 and manifest["sha256"] == digest(questions)
        and len(checks) == 7 and set(r["category"] for r in checks.values()) == set(CATEGORIES)
        and all(r["positive"]["passed"] and not r["negative"]["passed"] and not r["unclosed"]["passed"]
                and r["unclosed"]["error"] == "unterminated think block" for r in checks.values())
        and {r["question_id"] for r in suite.unsupported} == {"proof", "opaque-code", "zebra", "join", "future-instruction"}
        and all(r["reason"] for r in suite.unsupported)
        and packed["rejected"]["contaminated"] == 2 and packed["shared_32_byte_windows"] == OVERLAP
        and all(meta["sha256"] == digest(pack / name) and meta["records"] > 0 for name, meta in packed["files"].items())
        and training["steps"] == 2 and training["cold_equal"] and not any(training["fresh_evaluation"]["parity"].values())
        and exact_snapshot(export) and export["init_snapshot_sha256"] == base["snapshot_sha256"]
        and report["graded_categories"] == 5 and report["unsupported"] == list(suite.unsupported)
        and report["snapshot_sha256"] == export["snapshot_sha256"] and not calls
        and prefix["seeds"] == 100 and not prefix["failures"] and prefix["max_diff"] == 0.0
    )
    return dict(engineering="PASS" if qualified else "FAIL", scientific="N/A",
                export_manifest=manifest, verification=checks, unsupported=list(suite.unsupported), pack=packed,
                training=training, snapshot=export, evaluation=report, prefix=prefix, donor_forward_calls=calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    intent = out.with_suffix(".intent.json")
    head = git("rev-parse", "HEAD").decode().strip()
    if (out.is_relative_to(ROOT) or out.exists() or intent.exists() or git("status", "--porcelain")
            or git("rev-parse", "HEAD^").decode().strip() != BASE or not git("ls-tree", head, PREREG)):
        parser.error("run from the clean Phase 25 preregistration commit with a fresh external output")
    binding = dict(base=BASE, source_commit=head, source_tree=git("rev-parse", "HEAD^{tree}").decode().strip(),
                   prereg_sha256=digest(ROOT / PREREG))
    atomic(intent, binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="phase25-livebench-") as tmp:
        verification = run(Path(tmp))
    if git("rev-parse", "HEAD").decode().strip() != head or git("status", "--porcelain"):
        parser.error("the scored source changed")
    result = dict(schema="nexus.phase25-livebench-adapter.v1", **binding, offline=True,
                  platform=platform.platform(), torch=str(torch.__version__),
                  wall_seconds=time.perf_counter()-started, peak_rss_bytes=peak_rss(), **verification)
    atomic(out, result)
    print(json.dumps(dict(engineering=result["engineering"], supported=len(result["verification"]),
                          unsupported=len(result["unsupported"]), donor_forward_calls=result["donor_forward_calls"])))
    if result["engineering"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
