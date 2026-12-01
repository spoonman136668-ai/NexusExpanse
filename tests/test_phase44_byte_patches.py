"""Native byte-patch causality, cursor parity and legacy snapshot checks."""

import io

import pytest
import torch

from nexus_expanse.byte_patches import forward_patched
from nexus_expanse.cli import default_model
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.unified import NexusExpanseUnified


def test_flag_off_snapshot_and_logits():
    a, b = default_model(), default_model(patch_size=1)
    raw = torch.tensor([[0, 255, 17, 3]])
    assert torch.equal(a.forward_neural(raw)[0], b.forward_neural(raw)[0])
    assert a.snapshot(snapshot_quant="int8") == b.snapshot(snapshot_quant="int8")


@pytest.mark.parametrize("size", [2, 4, 8, 16])
def test_patch_stream_matches_full_through_rollover(size):
    model = default_model(patch_size=size)
    raw = torch.arange(51).reshape(1, -1)
    ref = model.forward_neural(raw)[0][0]
    for cut in (1, 3, 4, 7, 14, 29, 32, 37):
        assert torch.equal(ref[:cut], model.forward_neural(raw[:, :cut])[0][0])
    stream = model.backbone.new_kv_cache()
    rows = []
    for index, byte in enumerate(raw[0], 1):
        rows.append(stream.append(int(byte)))
        assert stream.global_entries == min(index // size + 1, stream.global_cache.limit)
    assert torch.equal(torch.stack(rows), ref)
    assert stream.global_cache.limit == model.max_seq_len // size
    assert stream.global_cache.kv[0][0].shape[1] == model.max_seq_len // size


def test_vectorized_training_path_matches_inference_and_has_gradients():
    with torch.no_grad():
        model = default_model(patch_size=4).backbone
        for length in (1, 7, 31, 32):
            raw = torch.arange(length).reshape(1, -1)
            logits = model.forward_neural(raw)[0]
            vectorized = forward_patched(model, raw)[0]
            torch.testing.assert_close(logits, vectorized, atol=4e-6, rtol=2e-5)
    model.requires_grad_(True).train()
    output = model.forward_neural(torch.arange(23).reshape(1, -1))[0]
    output.square().mean().backward()
    assert model.byte_patches.project.weight.grad.abs().max() > 0


def test_int8_resume_preserves_patch_alignment():
    runtime = default_model(patch_size=4)
    payload = runtime.snapshot(snapshot_quant="int8")
    assert torch.load(io.BytesIO(payload), weights_only=True)["config"]["patch_size"] == 4
    with forbid_donor_forward() as guard:
        model = NexusExpanseUnified.restore(payload, fast_decode=True)
        # 43 bytes cross the rolling global window and leave a partial patch.
        model.prefill(bytes(range(43)))
        other = NexusExpanseUnified.restore(model.snapshot(snapshot_quant="int8"))
        assert model.stream.snapshot() == other.stream.snapshot()
        for byte in bytes(range(255, 215, -1)):
            assert torch.equal(model.step(byte, adapt=False).mixed, other.step(byte, adapt=False).mixed)
        model.reset_context()
        assert model.stream.global_entries == 0 and not model.stream.partial
    assert guard.donor_forward_calls == 0


def test_2048_raw_context_has_512_global_kv_slots():
    from nexus_expanse.core import NexusExpanseByteCore

    for size, capacity in [(1, 2048), (4, 512)]:
        model = NexusExpanseByteCore(n_layers=1, dim=32, n_heads=4, ffn_mult=2,
                                    max_seq_len=2048, patch_size=size, dropout=0).eval()
        stream = model.new_kv_cache()
        cache = stream if size == 1 else stream.global_cache
        assert cache.limit == capacity
        assert all(keys.shape[1] == values.shape[1] == capacity for keys, values in cache.kv)
