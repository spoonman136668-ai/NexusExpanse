"""Offline cache, reference scorer, and checkpoint re-stitch qualification."""

from functools import partial
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from benchmarks import gate17_gpu_scaling_harness as training
from benchmarks.stem_training import SplitState, StemCache, byte_losses, byte_rho_weights, stem_forward, upper_logits
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified

CPU = torch.device("cpu")


def backbone(*, tied=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return NexusExpanseByteCore(n_layers=3, dim=32, n_heads=4, ffn_mult=2, max_seq_len=16,
                                    dropout=0, enable_skip=False, ffn_kind="dense", use_sdpa=True,
                                    untied_readout=not tied)


def test_bf16_cache_exact_boundary_and_unrounded_reference(tmp_path):
    model = backbone()
    data = bytes(range(256)) * 3
    fit = {"stream": data}
    context = 16
    make_batch = partial(training.make_batch, context=context, device=CPU)
    cache = StemCache(tmp_path / "stem_cache", fit, ("stream",), training.block_count,
                      context=context, width=model.dim, reference=True)
    key = dict(init_snapshot_sha256="a" * 64, dataset_sha256=hashlib.sha256(data).hexdigest())
    assert cache.prepare(model, 2, make_batch, CPU, "bf16", 2, key)
    assert not cache.prepare(model, 2, make_batch, CPU, "bf16", 2, key)
    # Compare fixed build geometry within two shards and verify a partial final block.
    for rows in ([(data, 0), (data, 1)], [(data, 32), (data, 33)], [(data, 46), (data, 47)]):
        batch, keep, _ = make_batch(rows)
        h, ref = cache.read(rows, CPU)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            native, mask = stem_forward(model, batch[:, :-1], 2)
            logits = model.forward_neural(batch[:, :-1])[0]
            expected_ref = byte_losses(logits, batch[:, 1:]).masked_fill(~keep, 0)
            assert torch.equal(native.bfloat16(), h)
            assert torch.equal(ref, expected_ref)
            assert torch.equal(upper_logits(model, native.bfloat16(), mask, 2), upper_logits(model, h, None, 2))

    shard = cache.directory / "hidden-000001.bin"
    with shard.open("r+b") as handle:
        byte = handle.read(1)
        handle.seek(0)
        handle.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        cache.prepare(model, 2, make_batch, CPU, "bf16", 2, key)
    assert cache.prepare(model, 2, make_batch, CPU, "bf16", 2, dict(key, init_snapshot_sha256="b"*64))
    assert not list(tmp_path.glob(".stem-cache-*"))


def test_excess_top_mask_ties_uniform_anchors_and_checkpointed_p20():
    excess = torch.tensor([[9., 9., 8., 7., 6., 5., 4., 3., 2., 1., 99.],
                           [1., 2., 10., 5., 11., 4., 99., 99., 99., 99., 99.]])
    keep = torch.tensor([[True] * 10 + [False], [True] * 6 + [False] * 5])
    weights = byte_rho_weights(excess, keep, .30, .05, 42)
    assert torch.equal(weights, byte_rho_weights(excess, keep, .30, .05, 42))
    assert weights[0, :3].tolist() == [1., 1., 1.]
    assert weights[1, [2, 4]].tolist() == [1., 1.]
    assert weights.sum(dim=1).tolist() == [10., 6.]
    assert sorted(weights[0][weights[0] > 0].tolist()) == [1., 1., 1., 7.]
    assert sorted(weights[1][weights[1] > 0].tolist()) == [1., 1., 4.]
    assert not weights[~keep].any()
    state = SplitState()
    assert not any(state.skip(value) for value in (1., 2., 3., 4., 5.))
    clone = SplitState()
    clone.load_state_dict(state.state_dict(), 0)
    assert state.skip(.5) and clone.skip(.5)
    assert clone.state_dict() == state.state_dict()


@pytest.mark.parametrize("rho", [False, True])
def test_native_train_and_export_restitches_frozen_blocks(tmp_path, rho):
    counts = CompactBigram.from_dense(np.zeros((256, 256), dtype="<u4"))
    source = tmp_path / "source.pt"
    source.write_bytes(NexusExpanseUnified(backbone(tied=True), counts).snapshot())
    fit, held = tmp_path / "fit", tmp_path / "held"
    fit.write_bytes(bytes(range(128)) * 6)
    held.write_bytes(bytes(range(128, 256)) * 3)
    options = ["--device", "cpu", "--dtype", "bf16", "--use-sdpa", "--train-file", fit, "--eval-file", held,
               "--init-snapshot", source, "--cache-stem-layers", "2", "--epochs", "2", "--steps-per-epoch", "3",
               "--eval-blocks", "2", "--batch-per-domain", "2", "--lr-schedule", "wsd", "--ema-decay", ".98"]
    if rho:
        options += ["--byte-rho-topk", ".30", "--byte-rho-anchor", ".05", "--byte-rho-skip-threshold"]

    def run(directory, *args):
        command = [sys.executable, "-m", "nexus_expanse.cli", "train", "--directory", directory, *options, *args]
        return subprocess.run(list(map(str, command)), cwd=training.ROOT, capture_output=True, check=True, timeout=120)

    directory, resumed = tmp_path / "direct", tmp_path / "resumed"
    exported, restored = tmp_path / "direct.pt", tmp_path / "resumed.pt"
    run(directory, "--epoch-limit", "2", "--save-snapshot", exported, "--snapshot-quant", "int8")
    run(resumed)
    run(resumed, "--until-complete", "--save-snapshot", restored, "--snapshot-quant", "int8")
    assert exported.read_bytes() == restored.read_bytes()
    summary = json.loads((directory / "gate17.json").read_bytes())
    resumed_summary = json.loads((resumed / "gate17.json").read_bytes())
    assert summary["donor_forward_calls"] == 0
    assert summary["checkpoint_sha256"] == resumed_summary["checkpoint_sha256"]
    assert resumed_summary["epochs"][1]["telemetry"]["stem_cache_built"] is False
    assert (directory / "stem_cache" / "manifest.json").is_file()
    assert not list((directory / "stem_cache").glob("*.bin"))
    final = torch.load(directory / summary["checkpoint"], weights_only=True)
    original = NexusExpanseUnified.restore(source.read_bytes()).backbone.state_dict()
    frozen = [name for name in original if name.startswith(("emb.", "pos_emb.", "layers.0.", "layers.1."))]
    assert all(torch.equal(original[name], final[name]) for name in frozen)
    assert not torch.equal(original["emb.weight"], final["readout.weight"])
    assert not torch.equal(original["layers.2.attn.out_proj.weight"], final["layers.2.attn.out_proj.weight"])
    packed = NexusExpanseUnified.restore(exported.read_bytes())
    assert packed.snapshot(snapshot_quant="int8") == exported.read_bytes()
    _, checks = snapshot_checks(packed)
    assert checks["exact_state"] and not any(checks["parity"].values()) and checks["round_trip_probabilities"] == 0
