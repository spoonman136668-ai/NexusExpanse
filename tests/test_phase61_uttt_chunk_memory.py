import numpy as np
import pytest
import torch

from benchmarks.prefix_causality_dev import run_uttt
from nexus_expanse.cli import parser
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified


def core(**options):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(61)
        return NexusExpanseByteCore(
            dim=32, n_layers=2, n_heads=4, ffn_mult=2, max_seq_len=8, dropout=0.0,
            enable_skip=False, **options,
        )


def active():
    return core(uttt_chunk_size=5, uttt_dim=8, uttt_layers=2)


def runtime(model):
    counts = np.zeros((256, 256), dtype=np.uint32)
    counts[97, 97] = 100_000
    return NexusExpanseUnified(model, CompactBigram.from_dense(counts))


def test_disabled_architecture_and_cli():
    default = core()
    explicit = core(uttt_chunk_size=0)
    x = torch.arange(8).unsqueeze(0)
    assert tuple(default.state_dict()) == tuple(explicit.state_dict())
    assert torch.equal(default.forward_neural(x)[0], explicit.forward_neural(x)[0])
    assert runtime(default).snapshot(snapshot_quant="int8") == runtime(explicit).snapshot(snapshot_quant="int8")
    args = parser().parse_args(["train", "--directory", "run", "--train-file", "train.bin"])
    assert (args.uttt_chunk_size, args.uttt_dim, args.uttt_layers) == (0, 64, 0)
    args = parser().parse_args([
        "train", "--directory", "run", "--train-file", "train.bin",
        "--uttt-chunk-size", "5", "--uttt-layers", "2", "--uttt-dim", "8",
    ])
    assert (args.uttt_chunk_size, args.uttt_dim, args.uttt_layers) == (5, 8, 2)
    with pytest.raises(ValueError, match="positive top-layer count"):
        core(uttt_chunk_size=5)


@torch.inference_mode()
def test_single_shared_update_after_last_byte():
    model = active().eval()
    assert torch.count_nonzero(model.uttt.gate) == 0
    stream = model.new_kv_cache()
    initial = stream.weight
    for byte in range(4):
        stream.append(byte)
        assert stream.weight is initial
    stream.append(4)
    keys, values = stream.pending
    expected = 0.5 * (values.transpose(-1, -2) @ keys) / model.uttt.chunk_size
    assert torch.count_nonzero(expected) > 0
    assert torch.equal(stream.weight, expected)
    previous = stream.weight
    stream.append(5)
    assert stream.weight is previous


def test_training_gradients_through_completed_chunks():
    model = active()
    with torch.no_grad():
        model.uttt.gate.fill_(0.3)
    x = torch.arange(23).reshape(1, -1)
    logits = model.forward_neural(x)[0]
    logits[:, -3:].square().mean().backward()
    for parameter in model.uttt.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


@torch.inference_mode()
def test_int8_live_cursor_fast_kv_and_no_sleep():
    with forbid_donor_forward() as guard:
        model = active()
        model.uttt.gate.fill_(0.5)
        unified = runtime(model)
        raw, checks = snapshot_checks(unified, snapshot_quant="int8")
        assert checks["exact_state"] and checks["round_trip_probabilities"] == 0
        stock, fast = [NexusExpanseUnified.restore(raw, fast_kv_cache=flag) for flag in (False, True)]
        raw_bytes = bytes([97] * 16 + [0, 255, 42])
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
    result = run_uttt()
    assert result["seeds"] == 100 and result["max_diff"] == 0.0 and result["fails"] == []


@torch.inference_mode()
def test_constant_allocated_state_through_4096():
    model = active().eval()
    stream = model.new_kv_cache(fast_kv_cache=True)
    memory_bytes = 4 * 4 * (8 * 8 + 2 * 5 * 8)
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
