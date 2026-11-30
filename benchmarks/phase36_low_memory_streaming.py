"""Frozen offline CPU gate for bounded shard staging and exact INT8 transport."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path.cwd() if "--worker" in sys.argv else ROOT))

import torch

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate_custody import peak_rss
from nexus_expanse import cli
from nexus_expanse import shard_stream_assimilation as streaming
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.donor_cache_io import GPT2_BYTES
from nexus_expanse.jepa import state_hash
from nexus_expanse.weight_editing import restore_skill

BASE = "f739f4d0b2dda589cbcf5b98562169ed5b3899ef"
PREREG = "docs/PHASE36_LOW_MEMORY_STREAMING_PREREG.md"
SEEDS = range(4701, 4706)
SHAPES = ((512, 8), (1024, 16))
INJECTED = "injected Phase 36 projection failure"


def fixture(directory, seed, width, depth):
    from safetensors.torch import save_file

    directory.mkdir()
    generator = torch.Generator().manual_seed(10000 * seed + width)
    donor_width = width + 64
    vocabulary = dict(GPT2_BYTES)
    for index in range(4_200 - len(vocabulary)):
        vocabulary[f"qa{index:04}z"] = len(vocabulary)
    weight_map = {}

    def random(*shape):
        return (torch.randn(shape, generator=generator) * 0.02).bfloat16()

    def save(name, tensors):
        name += ".safetensors"
        save_file(tensors, directory / name)
        weight_map.update(dict.fromkeys(tensors, name))

    save("embed", {"model.embed_tokens.weight": random(len(vocabulary), donor_width)})
    save("head", {"lm_head.weight": random(len(vocabulary), donor_width)})
    for layer in range(depth):
        stem = f"model.layers.{layer}."
        current = {
            stem + "self_attn.v_proj.weight": random(donor_width, donor_width),
            stem + "self_attn.o_proj.weight": random(donor_width, donor_width),
            stem + "mlp.up_proj.weight": random(270, donor_width),
        }
        key, down = stem + "mlp.down_proj.weight", random(donor_width, 270)
        if layer == 0:
            save("layer-00-start", current)
            save("layer-00-finish", {key: down})
        else:
            save(f"layer-{layer:02}", {**current, key: down})
    (directory / streaming.HF_INDEX).write_text(json.dumps(dict(weight_map=weight_map)), encoding="utf-8")
    (directory / streaming.HF_TOKENIZER).write_text(
        json.dumps({"decoder": {"type": "ByteLevel"}, "model": {"type": "BPE", "vocab": vocabulary}}),
        encoding="utf-8",
    )
    names = tuple(dict.fromkeys(weight_map.values()))
    return {name: dict(bytes=(directory / name).stat().st_size, sha256=digest(directory / name)) for name in names}


@torch.inference_mode()
def prefix_trials(skill, seeds):
    raw = torch.stack([torch.randint(256, (32,), generator=torch.Generator().manual_seed(seed))
                       for seed in seeds])
    other = raw.clone()
    other[:, 16:] = (other[:, 16:] + 17) % 256
    first = skill(raw)[:, :16]
    changed = skill(other)[:, :16]
    short = skill(raw[:, :16])
    differences = torch.maximum((first-changed).abs().amax(dim=(1, 2)), (first-short).abs().amax(dim=(1, 2)))
    return dict(zip(seeds, differences.tolist(), strict=True))


def worker(mode, donor, run_dir, seed, width, depth):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    stage = run_dir / "stage"
    stage.mkdir(parents=True)
    sentinel = stage / "keep.txt"
    sentinel.write_bytes(b"owner file")
    tempfile.tempdir = str(stage)
    downloads = []
    maximum, staged_peak = 0, 0
    snapshot = run_dir / "skill.pt"
    projected_peak = 0

    def download(name, directory):
        nonlocal maximum, staged_peak, projected_peak
        dest = directory / name
        if name.endswith(".safetensors"):
            if list(stage.rglob("*.safetensors")) or list(stage.rglob("*.incomplete")):
                raise RuntimeError("previous donor shard was still staged")
            projected_peak = max(projected_peak, sum(p.stat().st_size for p in stage.rglob("layer-*.pt")))
        shutil.copyfile(donor / name, dest)
        if name.endswith(".safetensors"):
            downloads.append(name)
            active = list(stage.rglob("*.safetensors"))
            maximum = max(maximum, len(active))
            staged_peak = max(staged_peak, sum(p.stat().st_size for p in active))
        return dest

    original_project = streaming._right_project

    def inject(weight, *args, **kwargs):
        if len(downloads) == 3:
            raise RuntimeError(INJECTED)
        return original_project(weight, *args, **kwargs)

    original_verify = streaming.verify_skill
    prequant = None

    def observe_verify(skill, **kwargs):
        nonlocal prequant
        prequant = state_hash(skill)
        return original_verify(skill, **kwargs)

    cmd = ["assimilate-zero-exec", "--hf-repo", "offline/multi-shard", "--out", str(snapshot),
           "--seed", str(seed), "--student-dim", str(width), "--student-layers", str(depth),
           "--snapshot-quant", "int8"]
    if mode in ("evict", "fault"):
        cmd.extend(("--evict-shards", "--staging-dir", str(stage)))
    stdout, stderr = io.StringIO(), io.StringIO()
    exit_code = 0
    with (redirect_stdout(stdout), redirect_stderr(stderr), forbid_donor_forward() as guard,
          patch.object(streaming, "_hf_source", return_value=(download, "a" * 40)),
          patch.object(streaming, "verify_skill", observe_verify),
          patch.object(streaming, "_right_project", inject if mode == "fault" else original_project)):
        try:
            cli.main(cmd)
        except SystemExit as exc:
            exit_code = exc.code

    progress = stderr.getvalue().splitlines()
    result = dict(exit_code=exit_code, stage=dict(
        peak_shards=maximum, peak_bytes=staged_peak, leftover_shards=len(list(stage.rglob("*.safetensors"))),
        leftover_incomplete=len(list(stage.rglob("*.incomplete"))),
        remaining_entries=sorted(p.name for p in stage.iterdir()), projected_peak_at_download=projected_peak,
        sentinel_exact=sentinel.read_bytes() == b"owner file", downloads=downloads,
    ), projection_peak_rss_bytes=peak_rss(), donor_forward_calls=guard.donor_forward_calls,
        progress=progress, archive_created=snapshot.is_file())
    if exit_code == 0:
        report = json.loads(stdout.getvalue())
        result.update(receipt=report, stdout_sha256=hashlib.sha256(stdout.getvalue().encode()).hexdigest(),
                      archive_sha256=digest(snapshot), prequant_weights_sha256=prequant,
                      restored_weights_sha256=state_hash(restore_skill(snapshot)))
        if mode == "evict":
            verified = io.StringIO()
            with redirect_stdout(verified):
                cli.main(["verify", "--snapshot", str(snapshot), "--snapshot-sha256", result["archive_sha256"]])
            result["verification"] = json.loads(verified.getvalue())
            count_seed = seed * 100 + (10 if width == SHAPES[1][0] else 0)
            skill = restore_skill(snapshot)
            result["geometry"] = [skill.readout.in_features, len(skill.core.layers),
                                  skill.core.layers[0].attn.num_heads]
            result["prefix"] = prefix_trials(skill, range(count_seed, count_seed + 10))
    result["worker_peak_rss_bytes"] = peak_rss()
    print(json.dumps(result, allow_nan=False))


def run_worker(source, mode, directory, donor, seed, width, depth):
    log = directory / f"{mode}.stderr.log"
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", mode, str(donor),
               str(directory / mode), str(seed), str(width), str(depth)]
    result = subprocess.run(command, cwd=source, capture_output=True, text=True)
    log.write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        return dict(worker_exit_code=result.returncode, error=result.stderr[-4000:])
    return json.loads(result.stdout)


def cleanup_ok(stage):
    return (stage["peak_shards"] == 1 and stage["leftover_shards"] == stage["leftover_incomplete"] == 0
            and stage["remaining_entries"] == ["keep.txt"] and stage["sentinel_exact"])


def verify_ok(receipt):
    return (receipt["status"] == "PASS" and receipt["snapshot_kind"] == "standalone_skill"
            and receipt["snapshot_quant"] == "int8" and receipt["exact_round_trip_state"]
            and receipt["round_trip_max_abs_diff"] == receipt["prefix_max_abs_diff"] == 0.0
            and receipt["donor_forward_calls"] == 0)


def check(directory, baseline, seed, width, depth):
    folder = directory / f"{seed}-{width}x{depth}"
    folder.mkdir()
    donor = folder / "donor"
    files = fixture(donor, seed, width, depth)
    work = [("base", baseline), ("evict", ROOT), ("fault", ROOT)]
    if seed == SEEDS[0]:
        work.append(("default", ROOT))
    arms = {name: run_worker(root, name, folder, donor, seed, width, depth) for name, root in work}
    row = dict(seed=seed, student=f"{width}x{depth}", fixture_shards=files, arms=arms)
    if any("error" in arm for arm in arms.values()):
        return dict(**row, passed=False)
    base, evict, fault = (arms[name] for name in ("base", "evict", "fault"))
    keys = ("archive_sha256", "prequant_weights_sha256", "restored_weights_sha256")
    stage, failure, receipt = evict["stage"], fault["stage"], evict.get("receipt", {})
    row["parity"] = {key: base.get(key) == evict.get(key) and bool(base.get(key)) for key in keys}
    row["default_identical"] = (None if "default" not in arms else all(
        base.get(key) == arms["default"].get(key) and base.get(key) is not None
        for key in (*keys, "stdout_sha256")))
    completed = [line for line in evict["progress"] if " evicted " in line]
    failed = [line for line in fault["progress"] if " failed " in line]
    row["passed"] = (
        all(row["parity"].values()) and row["default_identical"] is not False
        and base["exit_code"] == evict["exit_code"] == 0 and fault["exit_code"] == 2
        and all(arm["donor_forward_calls"] == 0 for arm in arms.values())
        and cleanup_ok(stage) and cleanup_ok(failure) and not fault["archive_created"]
        and stage["downloads"] == list(files) and failure["downloads"] == list(files)[:3]
        and receipt.get("shards") == files
        and receipt.get("peak_loaded_shards") == receipt.get("peak_disk_shards") == 1
        and receipt.get("leftover_staged_shards") == 0
        and receipt.get("peak_staged_bytes") == stage["peak_bytes"] == max(f["bytes"] for f in files.values())
        and receipt.get("staged_bytes_freed") == sum(f["bytes"] for f in files.values())
        and receipt.get("peak_rss_bytes", 0) > 0 and len(completed) == len(files)
        and all(re.search(r"staged_bytes_freed=[1-9][0-9]* peak_rss_bytes=[1-9][0-9]*$", line) for line in completed)
        and len(failed) == 1 and f"staged_bytes_freed={files[list(files)[2]]['bytes']}" in failed[0]
        and any(INJECTED in line for line in fault["progress"])
        and evict.get("geometry") == [width, depth, 16]
        and bool(evict.get("verification")) and verify_ok(evict["verification"])
        and evict["verification"]["snapshot_sha256"] == evict["archive_sha256"]
        and len(evict.get("prefix", {})) == 10 and all(value == 0.0 for value in evict["prefix"].values())
    )
    return row


def git(root, *args):
    return subprocess.check_output(["git", *args], text=True, cwd=root).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out, baseline = args.out.resolve(), args.baseline.resolve()
    commit = git(ROOT, "rev-parse", "HEAD")
    intent = out.with_suffix(".intent.json")
    log = out.with_suffix(".pytest.log")
    if (out.is_relative_to(ROOT) or any(path.exists() for path in (out, intent, log))
            or git(ROOT, "status", "--porcelain") or git(ROOT, "rev-parse", "HEAD^") != BASE
            or git(baseline, "rev-parse", "HEAD") != BASE or git(baseline, "status", "--porcelain")):
        parser.error("clean frozen source, clean v3.1.0 baseline and fresh external output required")
    bindings = dict(source_sha=commit, baseline_sha=BASE, protocol_sha256=digest(ROOT / PREREG),
                    benchmark_sha256=digest(Path(__file__)), platform=platform.platform(),
                    python=platform.python_version(), torch=str(torch.__version__),
                    safetensors=version("safetensors"), pytest=version("pytest"))
    atomic(intent, dict(binding=bindings, seeds=list(SEEDS), shapes=SHAPES))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    with tempfile.TemporaryDirectory(prefix="phase36-score-") as tmp, log.open("xb") as output:
        pytest_run = subprocess.Popen(["pytest", "-q"], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [(seed, width, depth, pool.submit(check, Path(tmp), baseline, seed, width, depth))
                    for seed in SEEDS for width, depth in SHAPES]
            for seed, width, depth, job in jobs:
                try:
                    row = job.result()
                except Exception as exc:
                    row = dict(seed=seed, student=f"{width}x{depth}", passed=False, error=str(exc))
                rows.append(row)
                print(seed, row["student"], "PASS" if row["passed"] else "FAIL", flush=True)
        pytest_code = pytest_run.wait()
    pytest_summary = log.read_text(encoding="utf-8").strip().splitlines()[-1]
    frozen = git(ROOT, "rev-parse", "HEAD") == commit and not git(ROOT, "status", "--porcelain")
    probes = [value for row in rows for value in row.get("arms", {}).get("evict", {}).get("prefix", {}).values()]
    verdict = "PASS" if frozen and all(row["passed"] for row in rows) and pytest_code == 0 else "FAIL"
    atomic(out, dict(verdict=verdict, binding=bindings, frozen_source_verified=frozen, results=rows,
                     prefix=dict(probes=len(probes), max_abs_difference=max(probes, default=None)),
                     pytest=dict(command="pytest -q", exit_code=pytest_code, summary=pytest_summary,
                                 stdout_sha256=digest(log))))
    print(verdict, pytest_summary, flush=True)
    return int(verdict != "PASS")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _, _, arm, donor, run, seed, width, depth = sys.argv
        worker(arm, Path(donor), Path(run), int(seed), int(width), int(depth))
    else:
        sys.exit(main())
