"""Run the frozen, strictly matched Phase 89 CPU development gate."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
from time import perf_counter

import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.patching import CompactBigram

from io import BytesIO
from nexus_expanse.snapshot_io import snapshot_checks

from nexus_expanse.unified import NexusExpanseUnified

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(10101, 10106))
STEPS = 160
CONTEXT = 48
WINDOWS = dict(prose=8, code=5, instruction=4, math=3)
PROTECTED = ("prose", "code", "instruction")

CONFIG = dict(dim=64, n_layers=4, n_heads=4, ffn_mult=2, ffn_kind="dense", dropout=0.,
              enable_skip=False, max_seq_len=CONTEXT, use_sdpa=True, fixed_eval_geometry=True)
DEVICE = torch.device("cpu")
WORDS = {
    "fit": ("cedar", "orchid", "harbor", "glacier", "marsh", "quartz", "spruce", "ocean"),
    "check": ("maple", "canyon", "grove", "bay", "meadow", "basalt", "cliff", "lagoon"),
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def windows(raw):
    return {raw[i:i + 32] for i in range(len(raw) - 31)}


def example(domain, rng, split):
    x, y, z = rng.sample(WORDS[split], 3)
    a, b = rng.sample(range(10, 1000), 2)
    if domain == "prose":
        verb = rng.choice(("shades", "shelters", "crosses", "follows", "covers", "marks"))
        return f"The {x} {verb} the {y} near the {z}. Site {a} recorded {b} sightings.\n"
    if domain == "code":
        return rng.choice((
            f"def {x}_{a}({y}):\n    return {y} + {b}  # {z}\n",
            f"const {x}_{a} = ({y}) => {y} * {b}; // {z}\n",
            f"fn {x}_{a}({y}: i32) -> i32 {{ {y} - {b} }} // {z}\n",
        ))
    if domain == "instruction":
        return f"Label {a}: put {x} before {y}, omit {z}.\nAnswer {b}: {x}, {y}.\n"
    return f"Exercise {x}_{a}: {a} + {b} = {a+b}; {b} * {a} = {a*b}.\n"


def corpora():
    excluded = ROOT / "benchmarks/fixtures/phase30_eval_ladder.jsonl"
    excluded_raw = excluded.read_bytes()
    blocked = windows(excluded_raw)
    split_sets = {}
    overlaps = {}
    result = {}
    manifest = {}
    for split, scale in (("fit", 10_240), ("check", 960)):
        rng = random.Random(f"phase84:{split}:v1")
        data = {}
        for domain, weight in WINDOWS.items():
            target = scale * weight
            raw = bytearray()
            while len(raw) < target:
                entry = example(domain, rng, split).encode()[:target - len(raw)]
                if windows(bytes(raw[-31:]) + entry).isdisjoint(blocked):
                    raw.extend(entry)
            data[domain] = bytes(raw)
        raw_windows = set().union(*(windows(raw) for raw in data.values()))
        assert raw_windows.isdisjoint(blocked)
        split_sets[split] = raw_windows
        blocked.update(raw_windows)
        overlaps[split] = {d: len(windows(raw) & windows(excluded_raw)) for d, raw in data.items()}
        manifest[split] = {d: dict(bytes=len(raw), sha256=sha256(raw).hexdigest()) for d, raw in data.items()}
        result[split] = data
    manifest["held_out_shared_32_byte_windows"] = {
        domain: len(windows(raw) & split_sets["fit"]) for domain, raw in result["check"].items()}
    manifest["repository_exclusion_fixture"] = dict(path=str(excluded.relative_to(ROOT)),
                                                      sha256=sha256(excluded_raw).hexdigest(),
                                                      shared_32_byte_windows=overlaps)
    return result["fit"], result["check"], manifest


def batch_rows(corpus, seed, step):
    return [(corpus[domain], scaling.shuffled_index(j, (len(corpus[domain]) - 1) // CONTEXT, seed + i))
            for i, (domain, count) in enumerate(WINDOWS.items()) for j in range(step * count, (step + 1) * count)]


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def train(seed, fit, ratio):
    torch.manual_seed(seed)
    model = NexusExpanseByteCore(**CONFIG, pkm_num_keys=64 if ratio else 0).train()
    common = (tensor for name,tensor in model.state_dict().items() if ".pkm." not in name)
    starting_hash = sha256(b"".join(tensor.numpy().tobytes() for tensor in common)).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    geometry = scaling.Geometry(seed, CONFIG["dim"], CONTEXT, 1, STEPS, 1, 1, CONFIG["n_layers"])

    counts = torch.zeros(4096, dtype=torch.long)
    per_batch_unique = []
    memory = model.layers[3].pkm if ratio else None
    if memory is not None:
        original_lookup = memory.lookup
        def lookup(x):
            indices, weights = original_lookup(x)
            histogram = indices.detach().flatten().bincount(minlength=4096)
            counts.add_(histogram)
            per_batch_unique.append(int((histogram > 0).sum()))
            return indices, weights
        memory.lookup = lookup
    elapsed = []
    target_bytes = 0
    for step in range(STEPS):
        rows = batch_rows(fit, seed, step)
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        batch, keep, valid = scaling.make_batch(rows, CONTEXT, DEVICE)
        scaling.update(model, optimizer, scaling.loss_for(model, batch, keep, "fp32", DEVICE))
        elapsed.append(perf_counter() - start)
        if step + 1 == STEPS // 2:
            checkpoint = BytesIO()
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state()), checkpoint)
        assert valid == sum(WINDOWS.values()) * CONTEXT
        target_bytes += valid
    if memory is not None:
        memory.lookup = original_lookup
    parts = (optimizer,)
    assert {int(state["step"]) for part in parts for state in part.state.values()} == {STEPS}
    state_bytes = tensor_bytes(optimizer.state_dict())
    restarted = NexusExpanseByteCore(**CONFIG, pkm_num_keys=64 if ratio else 0).train()
    cold = torch.optim.AdamW(restarted.parameters(), lr=.002, weight_decay=.01)
    saved = torch.load(BytesIO(checkpoint.getvalue()), weights_only=True)
    restarted.load_state_dict(saved["model"])
    cold.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["rng"])
    for step in range(STEPS // 2, STEPS):
        batch, keep, _ = scaling.make_batch(batch_rows(fit, seed, step), CONTEXT, DEVICE)
        cold.zero_grad(set_to_none=True)
        scaling.update(restarted, cold, scaling.loss_for(restarted, batch, keep, "fp32", DEVICE))
    assert all(torch.equal(v, restarted.state_dict()[k]) for k,v in model.state_dict().items())
    actual, expected = BytesIO(), BytesIO()
    torch.save(optimizer.state_dict(), actual)
    torch.save(cold.state_dict(), expected)
    assert actual.getvalue() == expected.getvalue()
    return model, dict(starting_hash=starting_hash, optimizer_steps=STEPS, target_bytes=target_bytes,
                       math_target_bytes=STEPS * CONTEXT * WINDOWS["math"],
                       mean_step_ms=statistics.mean(elapsed) * 1000,
                       optimizer="adamw",optimizer_state_bytes=state_bytes,pkm_num_keys=64 if ratio else 0,
                       exact_resume=True,resume_verification_steps=STEPS//2,
                       training_slot_counts=counts.tolist() if ratio else None,
                       batch_unique_value_rows=dict(min=min(per_batch_unique), max=max(per_batch_unique),
                                                    mean=statistics.mean(per_batch_unique)) if ratio else None)


@torch.inference_mode()
def score(model, held):
    model.eval()
    bpb = {}
    for domain, count in WINDOWS.items():
        batch, keep, valid = scaling.make_batch([(held[domain], j) for j in range(count * 2)], CONTEXT, DEVICE)
        loss = scaling.loss_for(model, batch, keep, "fp32", DEVICE, reduction="sum")
        bpb[domain] = float(loss) / (valid * math.log(2))
    return {**bpb, "aggregate": sum(bpb[d] * w for d, w in WINDOWS.items()) / sum(WINDOWS.values())}


@torch.inference_mode()
def verify_snapshot(model, path):
    runtime = NexusExpanseUnified(model, CompactBigram.restore(b"BG01"))
    raw, checks = snapshot_checks(runtime, snapshot_quant="int8")
    path.write_bytes(raw)
    max_diffs = {}
    traces = {}
    kv = {}
    for mode, options in (("ordinary", {}), ("fast", dict(fast_decode=True, fast_kv_cache=True))):
        left = NexusExpanseUnified.restore(raw, **options)
        right = NexusExpanseUnified.restore(left.snapshot(snapshot_quant="int8"), **options)
        assert raw == right.snapshot(snapshot_quant="int8")
        left.reader.minimum_probability = right.reader.minimum_probability = 2.
        events = bytes(range(CONTEXT + 9)) + b"\x00\xff\xc3\xa9"
        trace = []
        for byte in events:
            a, b = left.step(byte, adapt=False).mixed, right.step(byte, adapt=False).mixed
            assert torch.equal(a, b)
            trace.append(a)
        warm = left.snapshot(snapshot_quant="int8")
        assert warm == right.snapshot(snapshot_quant="int8")
        assert warm == NexusExpanseUnified.restore(warm, **options).snapshot(snapshot_quant="int8")
        max_diffs[mode] = 0.
        traces[mode] = torch.stack(trace)
        kv[mode] = left.stream.tensor_bytes
    cross_mode = (traces["ordinary"] - traces["fast"]).abs().max().item()
    assert cross_mode <= 1e-5  # The baseline cache kernels differ in floating point operation order.
    return dict(**checks, sha256=sha256(raw).hexdigest(), bytes=len(raw),
                parameters=sum(p.numel() for p in left.backbone.parameters()),
                parameter_schema={k: [list(v.shape), str(v.dtype)] for k, v in left.backbone.state_dict().items()},
                kv_bytes=kv, same_cache_replay_max_diff=max_diffs,
                ordinary_vs_fast_probability_max_diff=cross_mode, exact_rolling_repack=True)


@torch.inference_mode()
def decode_timing(paths, seed):
    raw = {name: path.read_bytes() for name, path in paths.items()}
    prompt = bytes(range(96)) + b"\x00\xff\xc3\xa9"
    times = {name: [] for name in paths}
    for trial in range(7):
        order = ("control", "treatment") if (seed + trial) % 2 else ("treatment", "control")
        for name in order:
            runtime = NexusExpanseUnified.restore(raw[name], fast_decode=True, fast_kv_cache=True)
            runtime.reader.minimum_probability = 2.
            runtime.prefill(prompt[:16], adapt=False)
            start = perf_counter()
            for byte in prompt[16:]:
                runtime.step(byte, adapt=False)
            if trial:
                times[name].append((perf_counter() - start) * 1000 / len(prompt[16:]))
    medians = {name: statistics.median(values) for name, values in times.items()}
    return dict(median_ms_per_byte=medians, treatment_to_control=medians["treatment"] / medians["control"])


@torch.inference_mode()
def prefix_probes(paths):
    restored = [NexusExpanseUnified.restore(path.read_bytes()).backbone.eval() for path in paths]
    result = []
    for probe in range(100):
        model = restored[probe % len(restored)]
        rng = torch.Generator().manual_seed(84000 + probe)
        raw = torch.randint(0, 256, (1, CONTEXT), generator=rng)
        prefix = 1 + (probe * 7) % (CONTEXT - 1)
        full = model.forward_neural(raw)[0][:, :prefix]
        short = model.forward_neural(raw[:, :prefix])[0]
        if not torch.equal(full, short):
            result.append(dict(probe=probe, max_diff=(full - short).abs().max().item()))
    return dict(probes=100, exact=100 - len(result), max_diff=max((row["max_diff"] for row in result), default=0.),
                failures=result)


def run_seed(seed, fit, held, out):
    arms = (("control", 0.), ("treatment", 1.))
    if seed % 2 == 0:
        arms = arms[::-1]
    runs = {name: train(seed, fit, ratio) for name, ratio in arms}
    assert runs["control"][1]["starting_hash"] == runs["treatment"][1]["starting_hash"]
    bpb = {}
    eval_counts = torch.zeros(4096,dtype=torch.long)
    for name,(model,_) in runs.items():
        if name == "treatment":
            memory = model.layers[3].pkm
            original = memory.lookup
            def evaluation_lookup(x):
                indices,weights = original(x)
                eval_counts.add_(indices.flatten().bincount(minlength=4096))
                return indices,weights
            memory.lookup = evaluation_lookup
            bpb[name] = score(model,held)
            memory.lookup = original
        else:
            bpb[name] = score(model,held)
    train_counts = torch.tensor(runs["treatment"][1].pop("training_slot_counts"))
    union = train_counts + eval_counts
    usage = {name:dict(unique_slots=int((counts>0).sum()), percent_slots=float((counts>0).sum())/4096*100,
                       selections=int(counts.sum()), largest_slot_fraction=float(counts.max()/counts.sum()))
             for name,counts in (("training",train_counts),("evaluation",eval_counts),("union",union))}
    for name,counts in (("training",train_counts),("evaluation",eval_counts),("union",union)):
        probabilities = counts.double() / counts.sum()
        nonzero = probabilities[probabilities > 0]
        usage[name]["effective_slots"] = float(torch.exp(-(nonzero * nonzero.log()).sum()))
    memory = runs["treatment"][0].layers[3].pkm
    pkm_total = sum(p.numel() for p in memory.parameters())
    dense_lookup = pkm_total - memory.V.numel()
    accounting = dict(pkm_total_parameters=pkm_total, dense_lookup_parameters=dense_lookup,
                      value_parameters=memory.V.numel(), active_value_rows_per_position=8,
                      active_value_parameters_per_position=8*memory.value_dim,
                      pkm_active_parameters_per_position=dense_lookup+8*memory.value_dim,
                      total_slots=4096, active_slot_fraction=8/4096,
                      optimizer_value_state="Dense AdamW state and weight decay touch the whole table.")
    files = {name: out / f"{seed}-{name}.int8" for name in runs}
    snapshots = {name: verify_snapshot(model, files[name]) for name, (model, _) in runs.items()}
    infer_a, infer_b = snapshots["control"], snapshots["treatment"]
    baseline_schema, treatment_schema = infer_a.pop("parameter_schema"), infer_b.pop("parameter_schema")
    assert all(treatment_schema[key] == value for key,value in baseline_schema.items())
    deltas = {d: bpb["treatment"][d] - bpb["control"][d] for d in bpb["control"]}
    return dict(seed=seed, slot_usage=usage, parameter_accounting=accounting, execution_order=list(runs), bpb=bpb, treatment_minus_control_bpb=deltas,
                quality_win=deltas["aggregate"] < 0, protected_pass=all(deltas[d] <= .01 for d in PROTECTED),
                strict_protected_pass=all(deltas[d] <= 0 for d in PROTECTED),
                training={name: values for name, (_, values) in runs.items()}, inference=snapshots,
                inference_parameter_delta=infer_b["parameters"] - infer_a["parameters"],
                kv_byte_delta={mode: infer_b["kv_bytes"][mode] - infer_a["kv_bytes"][mode] for mode in infer_a["kv_bytes"]},
                cpu_step_time_ratio=runs["treatment"][1]["mean_step_ms"] / runs["control"][1]["mean_step_ms"],
                cpu_decode=decode_timing(files, seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if git("status", "--porcelain"):
        raise ValueError("run scored compute at the clean preregistered commit")
    fit, held, manifest = corpora()
    if manifest != json.loads((ROOT / "docs/PHASE89_CORPUS_MANIFEST.json").read_text()):
        raise ValueError("streams differ from the preregistered manifest")
    args.out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with forbid_donor_forward() as guard:
        rows = []
        for seed in SEEDS:
            row = run_seed(seed, fit, held, args.out)
            rows.append(row)
            (args.out / f"seed-{seed}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        probes = {arm: prefix_probes([args.out / f"{seed}-{arm}.int8" for seed in SEEDS])
                  for arm in ("control", "treatment")}
    result = dict(source_sha=git("rev-parse", "HEAD"), source_tree=git("rev-parse", "HEAD^{tree}"),
                  corpus=manifest, geometry=CONFIG,  seeds=SEEDS,
                  per_seed=rows, prefix_probes=probes, donor_forward_calls=guard.donor_forward_calls,
                  python=platform.python_version(), torch=str(torch.__version__),
                  cpu=platform.machine())
    (args.out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
