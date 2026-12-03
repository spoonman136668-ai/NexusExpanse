import numpy as np
import pytest
import torch

from benchmarks.prefix_causality_dev import run_cdfwm
from nexus_expanse.cli import parser
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified


def core(**options):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(62)
        return NexusExpanseByteCore(
            dim=32, n_layers=2, n_heads=4, ffn_mult=2, max_seq_len=8, dropout=0.0,
            enable_skip=False, **options,
        )


def active():
    return core(cdfwm_dim=8, cdfwm_layers=2)


def runtime(model):
    counts = np.zeros((256, 256), dtype=np.uint32)
    counts[97, 97] = 100_000
    return NexusExpanseUnified(model, CompactBigram.from_dense(counts))


def test_disabled_architecture_and_cli():
    default = core()
    explicit = core(cdfwm_layers=0)
    x = torch.arange(8).unsqueeze(0)
    assert tuple(default.state_dict()) == tuple(explicit.state_dict())
    assert torch.equal(default.forward_neural(x)[0], explicit.forward_neural(x)[0])
    assert runtime(default).snapshot(snapshot_quant="int8") == runtime(explicit).snapshot(snapshot_quant="int8")
    args = parser().parse_args(["train", "--directory", "run", "--train-file", "train.bin"])
    assert (args.cdfwm_layers, args.cdfwm_dim, args.cdfwm_delimiters_hex) == (0, 32, None)
    args = parser().parse_args([
        "train", "--directory", "run", "--train-file", "train.bin",
        "--cdfwm-layers", "2", "--cdfwm-dim", "8", "--cdfwm-delimiters-hex", "2f",
    ])
    assert (args.cdfwm_layers, args.cdfwm_dim, args.cdfwm_delimiters_hex) == (2, 8, "2f")
    with pytest.raises(ValueError, match="must be nonempty and unique"):
        core(cdfwm_layers=1, cdfwm_delimiters_hex="2f2f")


@torch.inference_mode()
def test_single_delimiter_full_strength_recovery_after_distractors(monkeypatch):
    from nexus_expanse.cdfwm import DelimiterMemory

    model = core(cdfwm_layers=2, cdfwm_dim=8, cdfwm_delimiters_hex="2f").eval()
    stream = model.new_kv_cache()
    key = torch.zeros(1, 4, 8)
    value = torch.zeros_like(key)
    key[..., 0], value[..., 1] = 1, 1
    alpha, beta = torch.full((1, 4), 0.9), torch.ones(1, 4)
    writes = []
    reads = []

    def write(weight, hidden):
        writes.append(stream.position)
        return DelimiterMemory.update(weight, key, value, alpha, beta)

    first_layer_read = model.cdfwm.read

    def read(index, hidden, weight):
        if index == 0:
            reads.append((weight @ key.unsqueeze(-1)).squeeze(-1))
        return first_layer_read(index, hidden, weight)

    monkeypatch.setattr(model.cdfwm, "write", write)
    monkeypatch.setattr(model.cdfwm, "read", read)
    assert model.cdfwm.gate.count_nonzero() == 0
    stream.append(ord("."))
    stream.append(ord("/"))
    assert torch.count_nonzero(reads[-1]) == 0
    written = stream.weight
    for byte in b"a" * 128:
        stream.append(byte)
        assert stream.weight is written
    assert writes == [1]
    assert torch.equal(reads[-1], value)


@torch.inference_mode()
def test_mixed_batch_writes_only_delimiter_rows():
    from nexus_expanse.cdfwm import DelimiterStream

    stream = DelimiterStream(active().eval(), batch=2)
    stream.step(torch.tensor([46, 65]), writers=(0,))
    first = stream.weight[0].clone()
    assert torch.count_nonzero(first) > 0
    assert torch.count_nonzero(stream.weight[1]) == 0
    stream.step(torch.tensor([65, 46]), writers=(1,))
    assert torch.equal(stream.weight[0], first)
    assert torch.count_nonzero(stream.weight[1]) > 0


def test_training_gradients_through_delimiter_writes():
    model = active()
    with torch.no_grad():
        model.cdfwm.gate.fill_(0.3)
    x = torch.tensor(list(b"ab.cd:efghijklmnopqrst"))[None]
    logits = model.forward_neural(x)[0]
    logits[:, -3:].square().mean().backward()
    for parameter in model.cdfwm.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


@torch.inference_mode()
def test_int8_live_cursor_fast_kv_and_no_sleep():
    with forbid_donor_forward() as guard:
        model = active()
        model.cdfwm.gate.fill_(0.5)
        unified = runtime(model)
        raw, checks = snapshot_checks(unified, snapshot_quant="int8")
        assert checks["exact_state"] and checks["round_trip_probabilities"] == 0
        stock, fast = [NexusExpanseUnified.restore(raw, fast_kv_cache=flag) for flag in (False, True)]
        raw_bytes = b"a.a;aaaaaaaaaaaa" + bytes([0, 255, 42])
        logits = stock.forward_neural(torch.tensor([list(raw_bytes)]))[0][0]
        for pos, byte in enumerate(raw_bytes):
            for runtime_model in (stock, fast):
                actual = runtime_model.step(byte, adapt=False).patch
                assert torch.equal(actual, logits[pos].double().softmax(0))
        assert stock.reader.deep_calls == len(raw_bytes)
        saved = stock.snapshot(snapshot_quant="int8")
        restored = NexusExpanseUnified.restore(saved, fast_kv_cache=True)
        assert restored.snapshot(snapshot_quant="int8") == saved
        for byte in (0, 97, 255, 32):
            assert torch.equal(stock.step(byte).mixed, restored.step(byte).mixed)
        assert guard.donor_forward_calls == 0


def test_prefix_causality_one_hundred_probes():
    result = run_cdfwm()
    assert result["seeds"] == 100 and result["max_diff"] == 0.0 and result["fails"] == []


@torch.inference_mode()
def test_constant_allocated_state_through_4096():
    model = active().eval()
    stream = model.new_kv_cache(fast_kv_cache=True)
    memory_bytes = 4 * 4 * 8 * 8
    size = stream.tensor_bytes
    for count in range(1, 4097):
        stream.append(count % 256)
        if count in (512, 2048, 4096):
            assert stream.memory_bytes == memory_bytes
            assert stream.tensor_bytes == size
            assert torch.linalg.matrix_norm(stream.weight).max() <= 1.000001


def test_vicreg_observes_every_pre_norm_byte():
    from nexus_expanse.vicreg import VICReg, forward_with_pre_norm

    model = active()
    tokens = torch.arange(16).view(2, 8)
    (_, normalized, *_), pre_norm = forward_with_pre_norm(model, tokens)
    assert pre_norm.shape == (2, 8, 32)
    torch.testing.assert_close(model.out_norm(pre_norm), normalized)
    penalty = VICReg(0.1).penalty(pre_norm, torch.ones_like(tokens, dtype=torch.bool))
    penalty.backward()
    assert model.emb.weight.grad is not None
    assert torch.isfinite(model.emb.weight.grad).all()


def test_train_cli_exports_custom_delimiter_int8_snapshot(tmp_path):
    import json
    import subprocess
    import sys

    fit, held = tmp_path / "fit", tmp_path / "held"
    fit.write_bytes(b"a/b/c/d/e/f/g/h/" * 16)
    held.write_bytes(b"x/y/z/q/r/s/t/u/" * 8)
    snapshot = tmp_path / "model.pt"
    subprocess.run([
        sys.executable, "-m", "nexus_expanse.cli", "train", "--device", "cpu",
        "--train-file", str(fit), "--eval-file", str(held), "--directory", str(tmp_path / "run"),
        "--dim", "32", "--context", "8", "--layers", "2", "--cdfwm-layers", "2",
        "--cdfwm-dim", "8", "--cdfwm-delimiters-hex", "2f",
        "--epochs", "1", "--steps-per-epoch", "2", "--batch-per-domain", "2", "--eval-blocks", "2",
        "--save-snapshot", str(snapshot), "--snapshot-quant", "int8",
    ], check=True, capture_output=True)
    model = NexusExpanseUnified.restore(snapshot.read_bytes(), fast_kv_cache=True)
    assert model.backbone.cdfwm.delimiters == b"/"
    assert model.backbone.cdfwm.gate.count_nonzero() > 0
    verify = subprocess.check_output([
        sys.executable, "-m", "nexus_expanse.cli", "verify", "--snapshot", str(snapshot),
    ])
    result = json.loads(verify)
    assert result["status"] == "PASS"
    assert result["donor_forward_calls"] == 0


def test_fixtures_have_held_out_windows_and_matching_targets():
    from benchmarks.phase62_cdfwm_gate import BATCH, WINDOW, corpus_manifest, fixtures

    fit = [fixtures(7401, "fit", index, 2 * WINDOW) for index in range(4)]
    check = [fixtures(7401, "check", index, 2 * WINDOW) for index in range(4)]
    assert corpus_manifest(fit, check)["shared_32_byte_windows"] == 0
    for tokens, expected in [*fit, *check]:
        assert tokens.shape[0] == BATCH
        for index, (row, target) in enumerate(zip(tokens.tolist(), expected.tolist(), strict=True)):
            mapping = {row[4]: row[5]} if index % 2 == 0 else {row[1]: row[2], row[4]: row[5]}
            assert mapping[row[-2]] == target
            assert target not in row[-2 * (WINDOW - 1) - 1:]
