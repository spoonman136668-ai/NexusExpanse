"""Frozen three-domain CPU comparison for prompt-BPB specialist routing."""

import argparse
from contextlib import redirect_stdout
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import io
import json
import math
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
from benchmarks.phase34_bounded_agentic_runtime import write_jsonl
from nexus_expanse import cli
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.jepa import state_hash
from nexus_expanse.specialist_bank import load_bank
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch
from scripts.prepare_gpu_corpus import grams

BASE = "87b756b944b7ded9de89de1573ddc45303470b7f"
INITIAL_FREEZE = "758389cffb373f63149a539155aba7a91546d999"
FIRST_CORRECTION = "a67854a0c394325dbf37963f0d728791fe61a423"
PREREG = "docs/PHASE37_SPECIALIST_SNAPSHOT_BANK_PREREG.md"
SEEDS = range(4801, 4806)
DOMAINS = ("math", "code", "prose")
OPTIONS = dict(always_wake=True, no_episodic=True)
STEPS = 128
TRAIN_ROWS = 256
HELD_ROWS = 10
COLORS = ("amber", "silver", "cobalt", "violet", "ochre", "golden", "green", "gray")
NOUNS = ("heron", "fox", "robin", "owl", "hare", "stoat", "tern", "trout", "otter", "lark")
PLACES = ("valley", "orchard", "river", "harbor", "meadow", "marsh", "garden", "forest")
HELD_COLORS = ("scarlet", "indigo", "crimson", "bronze", "azure", "sable", "coral", "pearl")
HELD_PLACES = ("canyon", "lagoon", "ridge", "island", "prairie", "tundra", "village", "quarry")
VERBS = ("wandered", "waited", "sheltered", "rested", "stayed", "turned", "lingered", "returned")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def example(domain, rng, *, held=False):
    a, b, c = (rng.randrange(100, 9999) for _ in range(3))
    if domain == "math":
        text = (f"{a:04d}+{b:04d}=", f"{a+b:05d};{b:04d}*{c:04d}={b*c:08d}\n")
    elif domain == "code":
        text = (f"def w{a:x}(arg):\n    ", f"return (arg ^ 0x{b:x}) % {c}\n")
    else:
        color, second = rng.sample(HELD_COLORS if held else COLORS, 2)
        noun, other = rng.sample(NOUNS, 2)
        place, last = rng.sample(HELD_PLACES if held else PLACES, 2)
        verb = rng.choice(VERBS)
        text = (f"The {color} {noun} passed the {place}. ",
                f"A {second} {other} {verb} by the {last}.\n")
    return tuple(item.encode() for item in text)


def corpora(seed):
    train = {}
    for index, domain in enumerate(DOMAINS):
        rng = random.Random(seed * 100 + index)
        train[domain] = b"".join(prompt + suffix for prompt, suffix in
                                 (example(domain, rng) for _ in range(TRAIN_ROWS)))
    train_windows, train_crossings = set(), 0
    for raw in train.values():
        windows = set(grams(raw))
        train_crossings += len(train_windows & windows)
        train_windows.update(windows)
    held, held_windows = {}, set()
    for index, domain in enumerate(DOMAINS):
        rng = random.Random(seed * 100 + 50 + index)
        rows, blob = [], b""
        for _ in range(10_000):
            prompt, suffix = example(domain, rng, held=True)
            windows = set(grams(blob[-31:] + prompt + suffix))
            if windows & (train_windows | held_windows) or (prompt, suffix) in rows:
                continue
            rows.append((prompt, suffix))
            blob += prompt + suffix
            if len(rows) == HELD_ROWS:
                break
        if len(rows) != HELD_ROWS:
            raise ValueError(f"held fixture exhausted for {domain}")
        held[domain] = rows
        held_windows.update(grams(blob))
    provenance = dict(train_crossings=train_crossings, train_held_windows=len(train_windows & held_windows),
                      train={name: dict(bytes=len(raw), sha256=sha(raw)) for name, raw in train.items()},
                      held={name: dict(rows=len(rows), bytes=sum(len(p) + len(t) for p, t in rows),
                                       sha256=sha(b"".join(p+t for p,t in rows)))
                            for name, rows in held.items()})
    return train, held, provenance


def train_snapshot(data, seed, target):
    cpu = torch.device("cpu")
    geometry = scaling.Geometry(seed, 32, 48, 1, STEPS, 4, 1)
    model = scaling.model_for(geometry, "causal_attention_monarch", cpu).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    seen = 0
    for step in range(STEPS):
        rows = scaling.training_rows(data, geometry, step)
        batch, keep, count = scaling.make_batch(rows, geometry.context, cpu)
        loss = scaling.loss_for(model, batch, keep, "fp32", cpu)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite specialist training")
        loss.backward()
        scaling.finish_update(model, optimizer)
        seen += count
    snapshot = scaling.build_unified(model, data).snapshot(snapshot_quant="int8")
    target.write_bytes(snapshot)
    restored = NexusExpanseUnified.restore(snapshot)
    replay = restored.snapshot(snapshot_quant="int8")
    return dict(snapshot_sha256=sha(snapshot), neural_state_sha256=state_hash(restored.backbone),
                steps=STEPS, target_bytes=seen, exact_int8_replay=snapshot == replay)


def invoke(*arguments):
    stdout = io.StringIO()
    # Fix only the clock so JSON receipts can be compared byte for byte.
    ticks = iter(range(100_000))
    with redirect_stdout(stdout), patch("time.perf_counter", side_effect=lambda: float(next(ticks))):
        cli.main(list(map(str, arguments)))
    return json.loads(stdout.getvalue()), stdout.getvalue().encode()


def create_bank(directory, name, snapshots, names):
    path = directory / f"{name}.json"
    flags = [arg for label in names for arg in ("--specialist", f"{label}={snapshots[label]}")]
    result, _ = invoke("pack-specialist-bank", "--out", path, *flags)
    return path, result


def conditional_bits(model, prompt, suffix):
    model.reset_context()
    forecast = model.prefill(prompt, adapt=False)
    values = []
    for byte in suffix:
        values.append(-math.log2(max(float(forecast.mixed[byte]), 1e-300)))
        forecast = model.step(byte, adapt=False)
    return math.fsum(values)


def controls(archives, held):
    metrics = {}
    for name, path in archives.items():
        model = NexusExpanseUnified.restore(path.read_bytes(), fast_decode=True)
        model.reader.minimum_probability = 2.0
        model.no_episodic = True
        metrics[name] = {domain: [conditional_bits(model, prompt, suffix) for prompt, suffix in rows]
                         for domain, rows in held.items()}
        del model
    return metrics


def bpb(totals, held, domains=DOMAINS):
    return math.fsum(sum(totals[domain]) for domain in domains) / sum(
        len(suffix) for domain in domains for _, suffix in held[domain])


def score_routing(before, after, held, scores):
    cases = []
    early_before, early_after, routed_bits = {}, {}, {}
    for domain, rows in held.items():
        early_before[domain], early_after[domain], routed_bits[domain] = [], [], []
        for index, (prompt, suffix) in enumerate(rows):
            routed = after.route(prompt, **OPTIONS)
            name = routed.specialist.name
            loss = scores[name][domain][index]
            routed_bits[domain].append(loss)
            case = dict(domain=domain, target_bytes=len(suffix), prompt_sha256=sha(prompt),
                        routing=routed.report(), target_bits=loss)
            if domain != "prose":
                previous = before.route(prompt, **OPTIONS)
                previous_bits = scores[previous.specialist.name][domain][index]
                early_before[domain].append(previous_bits)
                early_after[domain].append(loss)
                case.update(before=previous.report(), before_target_bits=previous_bits)
            cases.append(case)
    right = sum(case["routing"]["specialist"] == case["domain"] for case in cases)
    old_domains = DOMAINS[:2]
    forgetting = {domain: bpb(early_after, held, (domain,)) - bpb(early_before, held, (domain,))
                  for domain in old_domains}
    return dict(correct=right, total=len(cases), accuracy=right/len(cases), pooled_bpb=bpb(routed_bits, held),
                domain_bpb={domain:bpb(routed_bits, held, (domain,)) for domain in held},
                earlier_before_bpb=bpb(early_before, held, old_domains),
                earlier_after_bpb=bpb(early_after, held, old_domains), forgetting_bpb=forgetting, cases=cases)


def probes(bank, held, seed):
    prompts = [held[domain][0][0] for domain in DOMAINS]
    engines = [VerifiedByteSearch(bank.snapshot(bank.route(prompt, **OPTIONS)), **OPTIONS)
               for prompt in prompts]
    outcomes = {}
    for index in range(20):
        rng_seed = seed * 100 + index
        rng = random.Random(rng_seed)
        prompt, engine = prompts[index % 3], engines[index % 3]
        prefix = rng.randbytes(7)
        first = engine.forecast_trace(prompt, prefix + rng.randbytes(8))
        second = engine.forecast_trace(prompt, prefix + rng.randbytes(8))
        short = engine.forecast_trace(prompt, prefix)
        outcomes[rng_seed] = max(float((trace[:len(short)] - short).abs().max()) for trace in (first, second))
    return dict(max_difference=max(outcomes.values()), outcomes=outcomes)


def task_pack(directory, held):
    path = directory / "tasks.jsonl"
    write_jsonl(path, [
        dict(suite="gsm8k", id="arithmetic", prompt=held["math"][0][0].decode(), answer=123, max_bytes=4),
        dict(suite="humaneval", id="function", prompt="def f(arg):\n    ",
             tests=[dict(args=[2], expected=3)], max_bytes=4),
        dict(suite="livebench", id="narrative", category="reasoning", turns=[held["prose"][0][0].decode()],
             ground_truth="otter", max_bytes=4),
    ])
    return path


def cli_checks(directory, bank_path, bank, held, source):
    tasks = task_pack(directory, held)
    ledger = directory / "routing.jsonl"
    flags = ("--specialist-bank", bank_path, "--always-wake", "--no-episodic")
    report, _ = invoke("eval-ladder", *flags, "--tasks-jsonl", tasks, "--ledger-jsonl", ledger)
    saved, = map(json.loads, ledger.read_bytes().splitlines())
    routes = report["routing"]
    valid_routes = len(routes) == 3 and all(
        item["snapshot_sha256"] == bank.members[item["specialist"]].snapshot_sha256
        and item["neural_state_sha256"] == bank.members[item["specialist"]].neural_state_sha256
        and item["method"] == "prompt_bpb" and set(item["prompt_bpb"]) == set(DOMAINS)
        for item in routes)
    repeats = {}
    for domain in DOMAINS:
        prompt = held[domain][0][0]
        common = ("--prompt-hex", prompt.hex(), "--max-bytes", "6", "--always-wake", "--no-episodic")
        receipt, emitted = invoke("generate", "--specialist-bank", bank_path, *common)
        _, replay = invoke("generate", "--specialist-bank", bank_path, *common)
        member = bank.members[receipt["routing"]["specialist"]]
        direct, _ = invoke("generate", "--snapshot", member.path, *common)
        routed = {k:v for k,v in receipt.items() if k not in ("routing", "specialist_bank_sha256", "route_mode",
                                                             "prefill_ms", "ms_per_byte")}
        plain = {k:v for k,v in direct.items() if k not in ("prefill_ms", "ms_per_byte")}
        repeats[domain] = dict(byte_exact=emitted == replay, direct_equal=routed == plain,
                               donor_forward_calls=receipt["donor_forward_calls"])
    return dict(ledger_valid=valid_routes and saved == {k:v for k,v in report.items()
                                                       if k not in ("tasks", "unsupported")}
                and saved["git_commit_sha"] == source and not saved["git_dirty"]
                and saved["tasks_sha256"] == digest(tasks) and saved["specialist_bank_sha256"] == digest(bank_path)
                and [dict(suite=t["suite"], id=t["id"], **t["routing"]) for t in report["tasks"]] == routes,
                routes=routes, ledger_sha256=digest(ledger), replay=repeats,
                donor_forward_calls=saved["donor_forward_calls"])


def legacy(directory, baseline, snapshot, held):
    tasks = task_pack(directory, held)
    live = directory / "live.jsonl"
    write_jsonl(live, [dict(question_id="legacy", category="math", turns=["1+2="], max_bytes=4)])
    program = """import itertools, sys
from unittest.mock import patch
from nexus_expanse import cli
clock = itertools.count()
def git(*args):
    return (sys.argv[1] + "\\n").encode() if args[0] == "rev-parse" else b""
with patch("time.perf_counter", side_effect=lambda: float(next(clock))), patch.object(cli.scaling, "git", git):
    cli.main(sys.argv[2:])
"""
    comparisons = {}
    for name, args in (
        ("generate", ("--prompt-hex", "312b323d", "--max-bytes", 4)),
        ("eval-livebench", ("--tasks-jsonl", live, "--candidates", 1, "--max-bytes", 4)),
        ("eval-ladder", ("--tasks-jsonl", tasks)),
    ):
        outputs, ledgers = [], []
        for label, root in (("base", baseline), ("phase37", ROOT)):
            ledger = directory / f"{label}.jsonl"
            extra = ("--ledger-jsonl", ledger) if name == "eval-ladder" else ()
            command = (name, "--snapshot", snapshot, "--always-wake", "--no-episodic", *args, *extra)
            outputs.append(subprocess.check_output([sys.executable, "-c", program, BASE, *map(str, command)], cwd=root))
            if extra:
                ledgers.append(ledger.read_bytes())
        result = json.loads(outputs[0])
        comparisons[name] = dict(exact_stdout=outputs[0] == outputs[1], stdout_sha256=sha(outputs[0]),
                                 donor_forward_calls=result["donor_forward_calls"],
                                 exact_ledger=None if not ledgers else ledgers[0] == ledgers[1])
    return comparisons


def measured(check, *arguments):
    try:
        return check(*arguments)
    except (Exception, SystemExit) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def seed_check(directory, seed, baseline, source):
    directory.mkdir()
    train, held, provenance = corpora(seed)
    snapshots = {name: directory / f"{name}.pt" for name in (*DOMAINS, "monolith")}
    training = {name: train_snapshot({scaling.STREAM:train[name]} if name != "monolith" else train,
                                     seed, target)
                for name, target in snapshots.items()}
    before_path, before_pack = create_bank(directory, "two", snapshots, DOMAINS[:2])
    after_path, after_pack = create_bank(directory, "three", snapshots, DOMAINS)
    before, after = load_bank(before_path), load_bank(after_path)
    controls_bits = controls(snapshots, held)
    control_bpb = {name:bpb(losses, held) for name, losses in controls_bits.items()}
    routing = score_routing(before, after, held, controls_bits)
    report = measured(cli_checks, directory, after_path, after, held, source)
    prefix = measured(probes, after, held, seed)
    comparisons = None
    if seed == SEEDS[0]:
        parity = directory / "legacy"
        parity.mkdir()
        comparisons = measured(legacy, parity, baseline, snapshots["math"], held)
    science = routing["accuracy"] >= .8 and all(routing["pooled_bpb"] < control_bpb[name] for name in DOMAINS)
    unchanged = all(before.members[name] == after.members[name] for name in DOMAINS[:2])
    bound = all(
        after.members[name].snapshot_sha256 == training[name]["snapshot_sha256"]
        and after.members[name].neural_state_sha256 == training[name]["neural_state_sha256"] for name in DOMAINS)
    forgetting = (unchanged and not any(routing["forgetting_bpb"].values())
                  and routing["earlier_before_bpb"] == routing["earlier_after_bpb"])
    engineering = (
        provenance["train_crossings"] == provenance["train_held_windows"] == 0
        and bound and before_pack["donor_forward_calls"] == after_pack["donor_forward_calls"] == 0
        and all(row["exact_int8_replay"] for row in training.values())
        and report.get("ledger_valid") and report["donor_forward_calls"] == 0
        and all(item["byte_exact"] and item["direct_equal"] and item["donor_forward_calls"] == 0
                for item in report["replay"].values())
        and prefix.get("max_difference") == 0.0
        and (comparisons is None or ("error" not in comparisons and all(
            item["exact_stdout"] and item["exact_ledger"] is not False and item["donor_forward_calls"] == 0
            for item in comparisons.values()))))
    return dict(seed=seed, corpus=provenance, training=training, two_bank_sha256=before.sha256,
                three_bank_sha256=after.sha256, routing=routing, control_pooled_bpb=control_bpb,
                cli=report, prefix=prefix, legacy=comparisons, earlier_pins_identical=unchanged,
                routing_pass=science, forgetting_pass=forgetting, engineering_pass=bool(engineering))


def worker(directory, seed, baseline, source):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with forbid_donor_forward() as guard:
        row = seed_check(directory, seed, baseline, source)
    print(json.dumps(dict(**row, donor_forward_calls=guard.donor_forward_calls), allow_nan=False))


def run_seed(directory, seed, baseline, source):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(directory / str(seed)),
           str(seed), str(baseline), source]
    process = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if process.returncode:
        return dict(seed=seed, error=process.stderr[-6000:], worker_exit=process.returncode)
    return json.loads(process.stdout)


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out, baseline = args.out.resolve(), args.baseline.resolve()
    source = git(ROOT, "rev-parse", "HEAD")
    intent, log = out.with_suffix(".intent.json"), out.with_suffix(".pytest.log")
    if (out.is_relative_to(ROOT) or any(p.exists() for p in (out, intent, log))
            or git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != FIRST_CORRECTION
            or git(ROOT, "rev-parse", f"{FIRST_CORRECTION}^") != INITIAL_FREEZE
            or git(ROOT, "rev-parse", f"{INITIAL_FREEZE}^") != BASE
            or git(baseline, "status", "--porcelain") or git(baseline, "rev-parse", "HEAD") != BASE):
        parser.error("expected clean frozen source, clean release baseline and fresh external output")
    bindings = dict(source_sha=source, baseline_sha=BASE, initial_freeze_sha=INITIAL_FREEZE,
                    first_correction_sha=FIRST_CORRECTION,
                    prereg_sha256=digest(ROOT / PREREG),
                    benchmark_sha256=digest(Path(__file__)), torch=str(torch.__version__),
                    numpy=version("numpy"), pytest=version("pytest"), python=platform.python_version())
    atomic(intent, dict(binding=bindings, seeds=list(SEEDS)))
    with tempfile.TemporaryDirectory(prefix="phase37-") as directory, log.open("xb") as tests_log:
        test = subprocess.Popen(["pytest", "-q"], cwd=ROOT, stdout=tests_log, stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(run_seed, Path(directory), seed, baseline, source) for seed in SEEDS]
            rows = [job.result() for job in jobs]
        for row in rows:
            print(row["seed"], {k:row.get(k) for k in ("routing_pass", "forgetting_pass", "engineering_pass", "error")},
                  flush=True)
        test_code = test.wait()
    frozen = git(ROOT, "rev-parse", "HEAD") == source and not git(ROOT, "status", "--porcelain")
    engineering = frozen and test_code == 0 and all(row.get("engineering_pass") for row in rows)
    successes = sum(row.get("routing_pass", False) for row in rows)
    right = sum(row.get("routing", {}).get("correct", 0) for row in rows)
    total = sum(row.get("routing", {}).get("total", 0) for row in rows)
    verdict = (engineering and successes >= 4 and total == 5 * len(DOMAINS) * HELD_ROWS and right/total >= .8
               and all(row.get("forgetting_pass") for row in rows))
    differences = [value for row in rows for value in row.get("prefix", {}).get("outcomes", {}).values()]
    summary = log.read_text(encoding="utf-8").strip().splitlines()[-1]
    atomic(out, dict(verdict="PASS" if verdict else "FAIL", engineering="PASS" if engineering else "FAIL",
                     binding=bindings, frozen_source_verified=frozen, routing_pass_seeds=successes,
                     overall_routing=dict(correct=right, total=total, accuracy=right/total if total else None),
                     prefix=dict(probes=len(differences), max_difference=max(differences, default=None)),
                     seeds=rows, pytest=dict(command="pytest -q", exit_code=test_code, summary=summary,
                                             stdout_sha256=digest(log))))
    print("PASS" if verdict else "FAIL", summary, flush=True)
    return int(not verdict)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _, _, directory, seed, baseline, source = sys.argv
        worker(Path(directory), int(seed), Path(baseline), source)
    else:
        sys.exit(main())
