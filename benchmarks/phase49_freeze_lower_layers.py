"""Frozen CPU qualification for half-frozen specialist fine-tuning."""
import argparse
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.phase48_muon_optimizer import CONTROL, git, int8_replay, save_state, tensor_bytes, validation
from nexus_expanse.donor_assimilation import forbid_donor_forward
from scripts.prepare_gpu_corpus import assert_disjoint, corpus_bytes

BASE = "42d673ee8e49f1742caca3d78bbe8f7e5b4668a7"
SEEDS = tuple(range(6101, 6106))
CPU = torch.device("cpu")
CONTEXT, WIDTH, LAYERS, FROZEN = 64, 96, 4, 2
PRETRAIN_STEPS, FINETUNE_STEPS, REPEATS = 96, 64, 3


def corpora(seed):
    general = dict(train=b"\n".join(corpus_bytes(seed, "train", domain, 8192) for domain in ("code", "prose")),
                   **{domain: corpus_bytes(seed, "eval", domain, 8192) for domain in ("code", "prose")})
    specialist = {split: corpus_bytes(seed, split, "math", 8192) for split in ("train", "eval")}
    assert_disjoint((general["train"], specialist["train"]),
                    dict(code=general["code"], prose=general["prose"], specialist=specialist["eval"]))
    return general, specialist


def batches(data, geometry, steps):
    train = {scaling.STREAM: data}
    return [scaling.make_batch(scaling.training_rows(train, geometry, i), geometry.context, CPU)
            for i in range(steps)]


def step(model, optimizer, batch, keep):
    optimizer.zero_grad(set_to_none=True)
    loss = scaling.loss_for(model, batch, keep, "fp32", CPU)
    return scaling.update(model, optimizer, loss)


def evaluate(model, geometry, general, specialist):
    return dict(general=validation(model, geometry, {key: general[key] for key in ("code", "prose")})["bpb"],
                specialist=validation(model, geometry, {scaling.STREAM: specialist["eval"]})["bpb"])


def fine_tune(geometry, initialization, specialist_batches, count, *, warmup=False):
    model = scaling.model_for(geometry, "causal_attention_skill", CPU)
    model.load_state_dict(initialization)
    scaling.freeze_lower_layers(model, count)
    optimizer, _ = scaling.training_optimizer(model, name="adamw", lr=scaling.DEFAULT_LR, exclude_frozen=count > 0)

    if warmup:
        for batch, keep, _ in specialist_batches[:4]:
            step(model, optimizer, batch, keep)
        return None

    elapsed, losses = [], []
    for i, (batch, keep, _) in enumerate(specialist_batches):
        start = perf_counter()
        loss = step(model, optimizer, batch, keep)
        elapsed.append(perf_counter() - start)
        losses.append(loss)
        if i + 1 == FINETUNE_STEPS // 2:
            midpoint = save_state(model, optimizer)
    return model, optimizer, midpoint, losses, sum(elapsed)


def exact_resume(geometry, initialization, specialist_batches, count, midpoint, losses, final):
    model = scaling.model_for(geometry, "causal_attention_skill", CPU)
    model.load_state_dict(initialization)
    scaling.freeze_lower_layers(model, count)
    optimizer, _ = scaling.training_optimizer(model, name="adamw", lr=scaling.DEFAULT_LR, exclude_frozen=count > 0)
    checkpoint = torch.load(BytesIO(midpoint), weights_only=True, map_location=CPU)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["rng"])
    tail = [step(model, optimizer, batch, keep) for batch, keep, _ in specialist_batches[FINETUNE_STEPS // 2:]]
    return tail == losses[FINETUNE_STEPS // 2:] and save_state(model, optimizer) == final


def score(seed):
    general, specialist = corpora(seed)
    geometry = scaling.Geometry(seed, WIDTH, CONTEXT, 1, FINETUNE_STEPS, 4, 24, layers=LAYERS)
    pretraining = batches(general["train"], geometry, PRETRAIN_STEPS)
    specialist_batches = batches(specialist["train"], geometry, FINETUNE_STEPS)
    pretrain = scaling.model_for(geometry, "causal_attention_skill", CPU)
    pretrain_opt, _ = scaling.training_optimizer(pretrain, name="adamw", lr=scaling.DEFAULT_LR)
    with forbid_donor_forward() as guard:
        for batch, keep, _ in pretraining:
            step(pretrain, pretrain_opt, batch, keep)
        initial_bpb = evaluate(pretrain, geometry, general, specialist)
        initialization = {key: value.clone() for key, value in pretrain.state_dict().items()}
        initialization_sha256 = scaling.state_hash(pretrain)

        initial_layers = [{key: value.detach().clone() for key, value in layer.named_parameters()}
                          for layer in pretrain.layers]
        run_arm = partial(fine_tune, geometry, initialization, specialist_batches)
        for count in (0, FROZEN):
            run_arm(count, warmup=True)
        samples = {0: [], FROZEN: []}
        first = {}
        for repetition in range(REPEATS):
            for count in ((0, FROZEN) if repetition % 2 == 0 else (FROZEN, 0)):
                result = run_arm(count)
                samples[count].append(result[-1])
                if repetition == 0:
                    first[count] = result

        results = {}
        for name, count in (("full", 0), ("half_frozen", FROZEN)):
            model, optimizer, midpoint, losses, _ = first[count]
            final = save_state(model, optimizer)
            restored = exact_resume(geometry, initialization, specialist_batches, count, midpoint, losses, final)
            drift, byte_equal = [], []
            for i, layer in enumerate(model.layers):
                pairs = [(p.detach(), initial_layers[i][key]) for key, p in layer.named_parameters()]
                drift.append(max(float((actual - initial).abs().max()) for actual, initial in pairs))
                byte_equal.append(all(torch.equal(actual.view(torch.int32), initial.view(torch.int32))
                                      for actual, initial in pairs))
            bpb = evaluate(model, geometry, general, specialist)
            results[name] = dict(bpb=bpb, general_forgetting=bpb["general"] - initial_bpb["general"],
                                 trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                                 optimizer_state_bytes=tensor_bytes(optimizer.state),
                                 seconds=samples[count], layer_max_abs_diff=drift, layer_bit_exact=byte_equal,
                                 exact_resume=restored,
                                 int8=int8_replay(model, {scaling.STREAM: general["train"]}, seed))
    full, frozen = results["full"], results["half_frozen"]
    time_ratio = median(frozen["seconds"]) / median(full["seconds"])
    params_saved = 1 - frozen["trainable_parameters"] / full["trainable_parameters"]
    state_saved = 1 - frozen["optimizer_state_bytes"] / full["optimizer_state_bytes"]
    general_delta = frozen["bpb"]["general"] - full["bpb"]["general"]
    specialist_delta = frozen["bpb"]["specialist"] - full["bpb"]["specialist"]
    preserves = frozen["layer_max_abs_diff"][:FROZEN] == [0.0] * FROZEN and all(frozen["layer_bit_exact"][:FROZEN])
    engineering = (preserves and all(d > 0 for d in frozen["layer_max_abs_diff"][FROZEN:])
                   and guard.donor_forward_calls == 0
                   and all(arm["exact_resume"] and arm["int8"]["exact"] and arm["int8"]["alphabet"] == 256
                           and arm["int8"]["donor_forward_calls"] == 0 for arm in results.values()))
    gate = engineering and general_delta < 0 and params_saved >= 0.25 and state_saved >= 0.25 and time_ratio < 0.9
    return dict(seed=seed, engineering=engineering, passed=gate, initialization_sha256=initialization_sha256,
                initial_bpb=initial_bpb, arms=results, general_bpb_delta=general_delta,
                specialist_bpb_delta=specialist_delta, specialist_within_002=specialist_delta <= 0.02,
                trainable_fraction_saved=params_saved, optimizer_state_fraction_saved=state_saved,
                median_step_time_ratio=time_ratio, donor_forward_calls=guard.donor_forward_calls,
                pretrain_target_bytes=sum(size for _, _, size in pretraining),
                finetune_target_bytes=sum(size for _, _, size in specialist_batches),
                corpus_sha256={domain: {split: sha256(raw).hexdigest() for split, raw in data.items()}
                               for domain, data in (("general", general), ("specialist", specialist))})


def flag_off_parity(baseline):
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        train, evaluation, snapshot, pack, ledger = (
            directory / name for name in ("train.bin", "eval.bin", "native.pt", "tasks.jsonl", "ledger.jsonl"))
        run = directory / "run"
        train.write_bytes(b"simple training bytes\n" * 8)
        evaluation.write_bytes(b"other evaluation text\n" * 8)
        pack.write_text(json.dumps(dict(suite="gsm8k", id="one", prompt="What is 2+3?",
                                        answer="The answer is: 5", max_bytes=24)) + "\n")
        report = {}
        for optimizer in ("adamw", "muon"):
            variants = []
            for root, args in ((baseline, []), (ROOT, []), (ROOT, ["--freeze-lower-layers", "0"])):
                for path in (snapshot, ledger):
                    path.unlink(missing_ok=True)
                if run.exists():
                    shutil.rmtree(run)

                def call(*command):
                    return subprocess.check_output([sys.executable, "-c", CONTROL, BASE, *map(str, command)], cwd=root)

                stdout = call("train", "--device", "cpu", "--train-file", train, "--eval-file", evaluation,
                              "--directory", run, "--skill-backbone", "--dim", 32, "--layers", 2, "--context", 32,
                              "--epochs", 1, "--steps-per-epoch", 2, "--batch-per-domain", 1, "--eval-blocks", 1,
                              "--snapshot-quant", "int8", "--save-snapshot", snapshot, "--optimizer", optimizer, *args)
                final = run / "gate17-final.pt"
                logits = call("logits", final)
                ladder = call("eval-ladder", "--snapshot", snapshot, "--tasks-jsonl", pack, "--ledger-jsonl", ledger,
                              "--always-wake", "--no-episodic", "--candidates", 2)
                variants.append(dict(train_stdout=stdout, training_weights=final.read_bytes(),
                                     epoch_checkpoint=(run / "gate17-epoch-01.pt").read_bytes(), logits=logits,
                                     int8_snapshot=snapshot.read_bytes(), ladder_stdout=ladder, ledger=ledger.read_bytes()))
            report[optimizer] = {name: dict(exact=all(variant[name] == raw for variant in variants[1:]),
                                             bytes=len(raw), sha256=sha256(raw).hexdigest())
                                 for name, raw in variants[0].items()}
        return report


def main(baseline, pytest_log):
    source = git(ROOT, "rev-parse", "HEAD")
    if (git(baseline, "rev-parse", "HEAD") != BASE or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(baseline, "status", "--porcelain") or git(ROOT, "status", "--porcelain")):
        raise SystemExit("expected a clean frozen Phase 49 commit and clean v3.10.0 comparator")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed in SEEDS:
        row = score(seed)
        rows.append(row)
        print(f"{seed} engineering={row['engineering']} pass={row['passed']} "
              f"general_delta={row['general_bpb_delta']:.6f} step_ratio={row['median_step_time_ratio']:.4f}",
              file=sys.stderr, flush=True)
    prefix_run = subprocess.run([sys.executable, "benchmarks/prefix_causality_dev.py"], cwd=ROOT,
                                capture_output=True, check=False)
    prefix = json.loads(prefix_run.stdout)
    off = flag_off_parity(baseline)
    print("Running bare offline pytest -q", file=sys.stderr, flush=True)
    env = os.environ | dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with pytest_log.open("wb") as log:
        suite = subprocess.run(["pytest", "-q"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    stdout = pytest_log.read_bytes()
    engineering = (all(row["engineering"] for row in rows) and prefix_run.returncode == 0 and not prefix["fails"]
                   and prefix["max_diff"] == 0.0 and prefix["seeds"] == 100
                   and all(item["exact"] for arm in off.values() for item in arm.values())
                   and suite.returncode == 0)
    passed = sum(row["passed"] for row in rows)
    print(json.dumps(dict(schema="nexus-phase49-freeze-lower-layers-dev-v1", source_sha=source,
                          source_tree=git(ROOT, "rev-parse", "HEAD^{tree}"), baseline_sha=BASE,
                          device="cpu", torch=str(torch.__version__), pretrain_steps=PRETRAIN_STEPS,
                          finetune_steps=FINETUNE_STEPS, timing_repetitions=REPEATS,
                          seeds=rows, seeds_passed=passed, prefix=prefix, flag_off=off,
                          pytest=dict(returncode=suite.returncode, stdout_sha256=sha256(stdout).hexdigest(),
                                      summary=stdout.decode(errors="replace").splitlines()[-1]),
                          verdicts=dict(engineering="PASS" if engineering else "FAIL",
                                        scientific_gate="PASS" if engineering and passed >= 4 else "NO_GO",
                                        deployment="DEV_ONLY_PENDING_AUDIT")), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--pytest-log", type=Path, required=True)
    args = parser.parse_args()
    main(args.baseline.resolve(), args.pytest_log.resolve())
