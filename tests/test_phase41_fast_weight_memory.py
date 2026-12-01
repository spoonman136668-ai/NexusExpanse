"""Fixed-window fast-weight causality, cursor custody, and opt-in controls."""

import json

import pytest
import torch

from nexus_expanse import cli
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.unified import NexusExpanseUnified


def prototype(seed, *, enabled=1, context=16, rank=8):
    torch.manual_seed(seed)
    return NexusExpanseByteCore(n_layers=1, dim=16, n_heads=2, ffn_mult=2,
                               max_seq_len=context, ffn_kind="dense", enable_skip=False,
                               dropout=0, fast_weight_layers=enabled, fast_weight_dim=rank)


def test_flag_off_identical():
    a, b = cli.default_model(), cli.default_model(fast_weight_layers=0, fast_weight_dim=64)
    raw = torch.tensor([[0, 255, 12, 74]])
    assert a.backbone.state_dict().keys() == b.backbone.state_dict().keys()
    assert all(torch.equal(t, b.backbone.state_dict()[key]) for key, t in a.backbone.state_dict().items())
    assert torch.equal(a.forward_neural(raw)[0], b.forward_neural(raw)[0])
    assert a.snapshot(snapshot_quant="int8") == b.snapshot(snapshot_quant="int8")


def test_gate_closed_and_read_before_write():
    model = prototype(40)
    memory = model.fast_weight_memory[0]
    hidden = torch.randn(2, 3, model.dim)
    assert torch.equal(memory(hidden), hidden)
    with torch.no_grad():
        memory.output_gate.fill_(1)
    changed = memory(hidden)
    assert torch.equal(changed[:, 0], hidden[:, 0])
    assert not torch.equal(changed[:, 1:], hidden[:, 1:])


def test_causal_stream_rollover_and_reset():
    core = prototype(41).eval()
    with torch.no_grad():
        core.fast_weight_memory[0].output_gate.fill_(1)
    observed = torch.arange(73).remainder(256).unsqueeze(0)
    full = core.forward_neural(observed)[0][0]
    cache = core.new_kv_cache()
    first = torch.stack([cache.append(x) for x in observed[0].tolist()])
    assert torch.equal(first, full)
    assert torch.equal(full[:31], core.forward_neural(observed[:, :31])[0][0])
    cache.reset()
    again = torch.stack([cache.append(x) for x in observed[0].tolist()])
    assert torch.equal(first, again)
    core.train()
    vectorized = core.forward_neural(observed)[0][0]
    torch.testing.assert_close(full, vectorized, atol=5e-6, rtol=1e-5)


def test_fast_weight_memory_footprint():
    cache = prototype(42).eval().new_kv_cache()
    memory_bytes, total_bytes = cache.memory_bytes, cache.tensor_bytes
    for i in range(4096):
        cache.append(i % 256)
        if i + 1 in (512, 2048, 4096):
            assert cache.memory_bytes == memory_bytes == 8 * 8 * 4
            assert cache.tensor_bytes == total_bytes


def test_cli_int8_and_live_snapshot_replay(tmp_path, capsys):
    snapshot = tmp_path / "fast.pt"
    cli.main(["verify", "--fast-weight-layers", "1", "--fast-weight-dim", "8",
              "--snapshot-quant", "int8", "--save-snapshot", str(snapshot)])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "PASS" and result["donor_forward_calls"] == 0
    with forbid_donor_forward() as guard:
        active = NexusExpanseUnified.restore(snapshot.read_bytes(), fast_decode=True)
        with torch.no_grad():
            active.backbone.fast_weight_memory[0].output_gate.fill_(1)
        active.reader.minimum_probability = 2.0
        for byte in range(80):
            active.step(byte, adapt=False)
        restored = NexusExpanseUnified.restore(active.snapshot(snapshot_quant="int8"))
        restored.reader.minimum_probability = 2.0
        assert torch.count_nonzero(restored.stream.memory[0]) > 0
        assert active.stream.memory_bytes == restored.stream.memory_bytes
        for byte in range(20):
            assert torch.equal(active.step(byte, adapt=False).mixed, restored.step(byte, adapt=False).mixed)
    assert guard.donor_forward_calls == 0


@pytest.mark.parametrize("layers,rank", [(-1, 8), (2, 8), (1, 0), (1, 65)])
def test_geometry_bounds(layers, rank):
    with pytest.raises(ValueError):
        prototype(41, enabled=layers, rank=rank)
