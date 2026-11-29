"""Frozen offline benchmark for persistent entity binding and relationship swaps."""

import argparse
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate17_gpu_scaling_harness import git
from nexus_expanse import cli
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.patching import CompactBigram
from nexus_expanse.unified import NexusExpanseUnified

BASE = "3f66907608a5d17cef8569de8ac1152916f867e9"
PREREG = ROOT / "docs/PHASE33_ENTITY_SLOT_BINDING_PREREG.md"
SEEDS = range(4401, 4406)
CONTEXT = 80
FIT_ROWS = 96
CHECK_ROWS = 32
STEPS = 96
BATCH = 4


def invoke(*argv):
    output = io.StringIO()
    with redirect_stdout(output):
        cli.main(list(map(str, argv)))
    return json.loads(output.getvalue())


def relationship_records(seed, count):
    rng = random.Random(seed)
    records = []
    entities = "ABCD"
    for _ in range(count):
        order = rng.sample(entities, len(entities))
        attrs = dict(zip(entities, rng.sample("uvwxyz", len(entities)), strict=True))
        links = dict(zip(entities, rng.sample(entities, len(entities)), strict=True))
        declarations = "".join(f"E{name}:{attrs[name]}>{links[name]};" for name in order)
        left, right = rng.sample(entities, 2)
        target = rng.choice((left, right))
        origin = right if target == left else left
        distractor_a = "".join(rng.choices("ghjklmnpq", k=10))
        distractor_b = "".join(rng.choices("ghjklmnpq", k=18))
        prompt = f"{declarations} [{distractor_a}] S{left}<>{right}; [{distractor_b}] E{target}=?"
        records.append((prompt.encode(), (attrs[origin] + links[origin]).encode()))
    return records


def model_for(seed, slots, *, context=CONTEXT):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return NexusExpanseByteCore(dim=32, n_layers=2, n_heads=4, ffn_mult=2, dropout=0.0,
                                    enable_skip=False, max_seq_len=context, ffn_kind="dense",
                                    untied_readout=True, entity_slots=slots)


def unified(model):
    return NexusExpanseUnified(model, CompactBigram.from_dense(np.zeros((256, 256), dtype="<u4")))


def tensors(records):
    return torch.tensor([list(prompt + answer) for prompt, answer in records])


def fit(model, records, seed):
    raw = tensors(records)
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, foreach=False)
    model.train()
    for _ in range(STEPS):
        batch = raw[rng.sample(range(len(raw)), BATCH)]
        logits = model.forward_neural(batch[:, :-1])[0]
        targets = batch[:, 1:]
        losses = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").view_as(targets)
        loss = 0.3 * losses.mean() + 0.7 * losses[:, -2:].mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


@torch.inference_mode()
def answer_bpb(archive, records):
    restored = NexusExpanseUnified.restore(archive)
    kind = ("attribute", "relationship")
    losses = []
    for row in tensors(records):
        logits = restored.forward_neural(row[None, :-1])[0][0, -2:].double()
        losses.append(-logits.log_softmax(-1).gather(1, row[-2:, None]).squeeze(1) / math.log(2))
    values = torch.stack(losses)
    return dict(answer_bpb=float(values.mean()), scored_bytes=values.numel(),
                **{f"{name}_bpb": float(values[:, index].mean()) for index, name in enumerate(kind)})


def probe_prefix(model, seed):
    failures, maximum = [], 0.0
    for index in range(20):
        rng = random.Random(seed * 100 + index)
        common = rng.randbytes(12)
        inputs = (common + rng.randbytes(19), common + rng.randbytes(19), common)
        a, b, c = (model.forward_neural(torch.tensor([list(raw)]))[0][:, :len(common)] for raw in inputs)
        delta = max(float((a - c).abs().max()), float((b - c).abs().max()))
        maximum = max(maximum, delta)
        if delta:
            failures.append(index)
    return dict(probes=20, max_diff=maximum, failures=failures)


@torch.inference_mode()
def virtual_full_logit(model, raw):
    window = model.max_seq_len
    prefix, recent = raw[:-window], raw[-window:]
    state = None
    if prefix:
        _, state = model.backbone.entity_binding(torch.tensor([list(prefix)]))
    logits = model.backbone.forward_neural(torch.tensor([list(recent)]), slot_state=state)[0]
    return logits[0, -1]


@torch.inference_mode()
def cache_probe(archive, seed):
    model = NexusExpanseUnified.restore(archive, fast_decode=True)
    rng = random.Random(seed + 33_000)
    shared = rng.randbytes(model.max_seq_len - 2)
    scalar = model.stream
    prefetched = scalar.rebuild(shared)
    ref_prefill = virtual_full_logit(model, shared)
    prefill = float((prefetched - ref_prefill).abs().max())
    candidates = scalar.fork_candidates(3, max_appends=8)
    histories = [bytearray(shared) for _ in range(3)]
    scalar_delta, batch_delta = 0.0, 0.0
    for _ in range(8):
        bytes_now = tuple(rng.randrange(256) for _ in histories)
        results = candidates.append(bytes_now)
        next_scalar = scalar.append(bytes_now[0])
        for idx, (row, byte) in enumerate(zip(histories, bytes_now, strict=True)):
            row.append(byte)
            expected = virtual_full_logit(model, bytes(row))
            batch_delta = max(batch_delta, float((results[idx] - expected).abs().max()))
            if idx == 0:
                scalar_delta = max(scalar_delta, float((next_scalar - expected).abs().max()))
    return dict(prefill_max_diff=prefill, scalar_max_diff=scalar_delta, batch_max_diff=batch_delta)


def train_cli(*argv):
    out = subprocess.check_output([sys.executable, "-m", "nexus_expanse.cli", *map(str, argv)], cwd=ROOT, text=True)
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")]


def cold_resume(directory):
    fit_file, check_file = (directory / name for name in ("fit.bin", "check.bin"))
    fit_file.write_bytes(b"".join(prompt + ans for prompt, ans in relationship_records(74401, 5)))
    check_file.write_bytes(b"".join(prompt + ans for prompt, ans in relationship_records(84401, 5)))
    options = ("train", "--train-file", fit_file, "--eval-file", check_file, "--device", "cpu",
               "--seed", 4401, "--dim", 32, "--context", 32, "--epochs", 2, "--steps-per-epoch", 2,
               "--batch-per-domain", 1, "--eval-blocks", 1, "--skill-backbone", "--entity-slots", 8)
    outputs, receipts, reports = [], [], []
    for sliced, name in ((False, "continuous"), (True, "resumed")):
        target, output = directory / name, directory / f"{name}.pt"
        base = (*options, "--directory", target, "--epoch-limit", 1 if sliced else 2)
        if sliced:
            train_cli(*base)
        report = train_cli(*base, "--save-snapshot", output, "--snapshot-quant", "int8")[-1]
        receipts.append(json.loads((target / "gate17.json").read_bytes()))
        outputs.append(output.read_bytes())
        reports.append(report)
    expected, resumed = receipts
    same_weights = expected["final_hash"] == resumed["final_hash"]
    same_epochs = [row["sha256"] for row in expected["epochs"]] == [row["sha256"] for row in resumed["epochs"]]
    exact = (same_weights and same_epochs and outputs[0] == outputs[1]
             and all(receipt["cold_equal"] for receipt in receipts))
    return dict(exact=exact, epoch_checkpoints_equal=same_epochs, weight_hashes_equal=same_weights,
                archive_bytes_equal=outputs[0] == outputs[1], continuous=reports[0], resumed=reports[1],
                donor_forward_calls=sum(row["donor_forward_calls"] for row in reports))


def default_release_parity(directory):
    release = directory / "release"
    release.mkdir()
    archive = directory / "release.tar"
    archive.write_bytes(git("archive", BASE))
    with tarfile.open(archive) as data:
        data.extractall(release, filter="data")
    snapshot = directory / "default.pt"
    snapshot.write_bytes(cli.default_model().snapshot(snapshot_quant="int8"))
    script = (
        "import hashlib, json, torch; from nexus_expanse import cli; torch.set_num_threads(1); "
        "m=cli.default_model(); print(json.dumps({q:hashlib.sha256(m.snapshot(snapshot_quant=q)).hexdigest() "
        "for q in ('fp32','fp16','int8')}))"
    )
    reports = []
    for cwd in (release, ROOT):
        digests = json.loads(subprocess.check_output([sys.executable, "-c", script], cwd=cwd, text=True))
        shared = ["--snapshot", str(snapshot), "--prompt-text", "41+1=", "--max-bytes", "14"]
        commands = [
            ("generate", *shared),
            ("search-verified", *shared, "--verifier", "arithmetic", "--always-wake", "--no-episodic",
             "--candidates", "4"),
        ]
        keys = {"prefill_ms", "ms_per_byte", "wall_ms"}
        outputs = {}
        for args in commands:
            value = json.loads(subprocess.check_output([sys.executable, "-m", "nexus_expanse.cli", *args],
                                                       cwd=cwd, text=True))
            outputs[args[0]] = {k: v for k, v in value.items() if k not in keys}
        reports.append(dict(archive_sha256=digests, inference=outputs))
    return dict(exact=reports[0] == reports[1], release=reports[0], phase33=reports[1])


def seed_run(directory, seed):
    directory.mkdir()
    train_rows = relationship_records(seed + 10_000, FIT_ROWS)
    held = relationship_records(seed + 20_000, CHECK_ROWS)
    if {prompt for prompt, _ in train_rows} & {prompt for prompt, _ in held}:
        raise ValueError("FIT and CHECK prompts overlap")
    measurements = {}
    for count in (0, 8):
        model = model_for(seed, count)
        fit(model, train_rows, seed)
        runtime = unified(model)
        fp32 = runtime.snapshot()
        measurements[count] = answer_bpb(fp32, held)
        if count:
            int8, round_trip = cli.snapshot_checks(runtime, snapshot_quant="int8")
    slotted = directory / "slots.pt"
    slotted.write_bytes(int8)
    verify = invoke("verify", "--snapshot", slotted)
    diversity = []
    for prompt, _ in held[:8]:
        inspection = invoke("inspect-slots", "--snapshot", slotted, "--prompt-hex", prompt.hex())
        distinct = len({inspection["binding_winners"][offset] for offset in (1, 8, 15, 22)})
        finite = all(math.isfinite(w) for row in inspection["relationship_weights"] for w in row)
        diversity.append(dict(active_slots=inspection["active_slots"], entity_slots_used=distinct, finite=finite,
                              donor_forward_calls=inspection["donor_forward_calls"]))
    prefix = probe_prefix(NexusExpanseUnified.restore(int8), seed)
    cached = cache_probe(int8, seed)
    base, slots = measurements[0], measurements[8]
    calls = verify["donor_forward_calls"] + sum(row["donor_forward_calls"] for row in diversity)
    gates = dict(answer_bpb=slots["answer_bpb"] < base["answer_bpb"],
                 diversity=max(row["entity_slots_used"] for row in diversity) >= 2
                 and all(row["finite"] for row in diversity),
                 cache_exact=not any(cached.values()), prefix_exact=prefix["max_diff"] == 0.0,
                 int8_exact=(verify["status"] == "PASS" and verify["exact_state"]
                             and verify["round_trip_probabilities"] == 0.0
                             and not any(verify["parity"].values())),
                 zero_donor=calls == 0)
    return dict(seed=seed, gates=gates, baseline=base, entity_slots_8=slots,
                delta_bpb=slots["answer_bpb"] - base["answer_bpb"], diversity=diversity,
                prefix=prefix, cache=cached, int8_restore=round_trip, donor_forward_calls=calls,
                int8_sha256=digest(slotted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    intent = out.with_suffix(".intent.json")
    head = git("rev-parse", "HEAD").decode().strip()
    if (out.is_relative_to(ROOT) or out.exists() or intent.exists() or git("status", "--porcelain")
            or git("rev-parse", "HEAD^").decode().strip() != BASE or not git("ls-tree", head, str(PREREG.relative_to(ROOT)))):
        parser.error("run from the clean Phase 33 preregistration commit with a fresh external output")
    binding = dict(base=BASE, source_commit=head, source_tree=git("rev-parse", "HEAD^{tree}").decode().strip(),
                   prereg_sha256=digest(PREREG))
    atomic(intent, binding)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work, forbid_donor_forward() as guard:
        directory = Path(work)
        seeds = [seed_run(directory / str(seed), seed) for seed in SEEDS]
        resume = cold_resume(directory)
        default = default_release_parity(directory)
    counts = {name: sum(row["gates"][name] for row in seeds) for name in seeds[0]["gates"]}
    donor = guard.donor_forward_calls + resume["donor_forward_calls"]
    passed = all(value >= (4 if name == "answer_bpb" else 5) for name, value in counts.items())
    verdict = "PASS" if passed and resume["exact"] and default["exact"] and not donor else "FAIL"
    atomic(out, dict(verdict=verdict, passed_seeds=counts, binding=binding, seeds=seeds, cold_resume=resume, default_release_parity=default,
                     prefix_probes=100, donor_forward_calls=donor, torch_version=str(torch.__version__),
                     python_version=platform.python_version()))
    print(json.dumps(dict(verdict=verdict, passed_seeds=counts, output=str(out))))
    raise SystemExit(verdict != "PASS")


if __name__ == "__main__":
    main()
