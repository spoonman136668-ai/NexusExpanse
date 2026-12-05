import json
import subprocess
import sys

import pytest
import torch

from benchmarks.prefix_causality_dev import run_boundary
from nexus_expanse.boundary_compute import boundary_mask
from nexus_expanse.cli import default_model, parser
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified


def core(**kwargs):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(65)
        return NexusExpanseByteCore(dim=32, n_layers=2, ffn_mult=2, max_seq_len=16, dropout=0.0,
                                    **kwargs)


def test_boundary_is_causal_and_configurable():
    raw = torch.tensor([list(b"abcdefgh :ghijk."), list(b"abcd efghijklmn.")])
    mask = boundary_mask(raw, 4)
    assert [torch.nonzero(row).flatten().tolist() for row in mask] == [
        [0, 4, 8, 9, 13, 15], [0, 4, 8, 12, 15],
    ]
    for cut in range(1, raw.shape[1]):
        assert torch.equal(mask[:, :cut], boundary_mask(raw[:, :cut], 4))
    assert boundary_mask(raw, 1).all()
    args = parser().parse_args(["train", "--directory", "out", "--train-file", "train.bin"])
    assert (args.boundary_upper_start, args.boundary_mode, args.boundary_stride_cap) == (-1, "structural", 16)
    assert core().boundary_gate is None
    with pytest.raises(ValueError, match="invalid boundary"):
        core(boundary_upper_start=2)


def test_training_compacts_upper_input_and_fuses_gradients():
    model = core(boundary_upper_start=1, boundary_stride_cap=4)
    raw = torch.tensor([list(b"abcdabcd"), list(b"a...b.cd")])
    counts = boundary_mask(raw, 4).sum(1).tolist()
    shapes = []
    handles = [layer.register_forward_pre_hook(lambda _layer, args: shapes.append(args[0].shape[:2]))
               for layer in model.layers]
    try:
        full = model.forward_neural(raw)[0]
    finally:
        for handle in handles:
            handle.remove()
    assert shapes == [(2, 8), (2, max(counts))]
    short = model.forward_neural(raw[:, :5])[0]
    torch.testing.assert_close(full[:, :5], short, atol=1e-5, rtol=1e-5)
    full.square().mean().backward()
    assert model.boundary_gate.grad.abs() > 0
    assert all(layer.attn.in_proj_weight.grad.abs().max() > 0 for layer in model.layers)


@torch.inference_mode()
@pytest.mark.parametrize("lower_dim", [0, 16])
def test_cache_updates_upper_only_at_boundaries_and_replays_int8(lower_dim):
    with forbid_donor_forward() as guard:
        model = core(boundary_upper_start=1, boundary_stride_cap=5, lower_dim=lower_dim)
        raw, checks = snapshot_checks(NexusExpanseUnified(model, default_model().reader.counts),
                                      snapshot_quant="int8")
        assert checks["exact_state"] and checks["round_trip_probabilities"] == 0.0
        for fast in (False, True):
            runtime = NexusExpanseUnified.restore(raw, fast_kv_cache=fast)
            sequence = list(b"abcdefgh xyz:=;abcdefghijklmnop")
            inputs = torch.tensor([sequence])
            full = runtime.forward_neural(inputs)[0][0]
            mask = boundary_mask(inputs, 5)[0]
            for index, byte in enumerate(sequence):
                held = runtime.stream.upper_hidden
                result = runtime.step(byte, adapt=False).patch
                expected = full[index].double().softmax(0)
                assert torch.equal(result, expected)
                assert runtime.stream.upper_slots == (int(mask[max(0, index - 15):index + 1].sum()),)
                if not mask[index]:
                    assert runtime.stream.upper_hidden is held
            live = runtime.snapshot(snapshot_quant="int8")
            restored = NexusExpanseUnified.restore(live, fast_decode=True, fast_kv_cache=not fast)
            assert restored.snapshot(snapshot_quant="int8") == live
            assert torch.equal(restored.step(255, adapt=False).mixed, runtime.step(255, adapt=False).mixed)
        assert guard.donor_forward_calls == 0


def test_boundary_prefix_probes():
    report = run_boundary()
    assert report["seeds"] == 100 and report["max_diff"] == 0.0 and not report["fails"]


@pytest.mark.parametrize(("lower_dim", "shell"), [(0, False), (16, False), (16, True)])
def test_training_cli_exports_verified_int8_and_search_matches_fast_kv(tmp_path, lower_dim, shell):
    fit, held = tmp_path / "fit", tmp_path / "held"
    fit.write_bytes(b"far shore wind.\n" * 24)
    held.write_bytes(b"long shelf ice.\n" * 16)
    snapshot = tmp_path / "model.pt"
    base = [sys.executable, "-m", "nexus_expanse.cli"]
    options = ["--local-byte-shell", "--local-conv-kernel", "3"] if shell else ["--boundary-upper-start", "1"]
    subprocess.run([*base, "train", "--device", "cpu", "--train-file", str(fit), "--eval-file", str(held),
                    "--directory", str(tmp_path / "run"), "--dim", "32", "--context", "8", "--layers", "2",
                    "--epochs", "1", "--steps-per-epoch", "2", "--batch-per-domain", "2", "--eval-blocks", "2",
                    *options, "--boundary-stride-cap", "5", "--lower-dim", str(lower_dim),
                    "--save-snapshot", str(snapshot), "--snapshot-quant", "int8"], check=True,
                   stdout=subprocess.DEVNULL)
    report = json.loads(subprocess.check_output([*base, "verify", "--snapshot", str(snapshot)]))
    assert report["status"] == "PASS" and report["donor_forward_calls"] == 0
    restored = NexusExpanseUnified.restore(snapshot.read_bytes())
    assert restored.backbone.boundary_upper_start == (0 if shell else 1)
    assert restored.backbone.boundary_stride_cap == 5
    assert (restored.backbone.local_encoder is not None) == shell
    assert restored.backbone.local_conv_kernel == (3 if shell else 5)
    assert restored.backbone.lower_dim == lower_dim
    command = [*base, "search-verified", "--snapshot", str(snapshot), "--candidates", "2",
               "--prompt-text", "Read.\n1 + 3 =", "--verifier", "arithmetic", "--max-bytes", "8",
               "--always-wake", "--no-episodic"]
    first, fast = [json.loads(subprocess.check_output(command + extra)) for extra in ([], ["--fast-kv-cache"])]
    assert fast.pop("fast_kv_cache") is True
    assert fast.pop("kv_evict_stride") == 1 and fast.pop("fast_bf16_decode") is False
    first.pop("wall_ms")
    fast.pop("wall_ms")
    assert first == fast and first["donor_forward_calls"] == 0
