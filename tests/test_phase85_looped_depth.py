import torch
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.patching import CompactBigram
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.snapshot_io import snapshot_checks


def test_loop_gradients_and_causal_int8_replay():
    torch.set_num_threads(1)
    torch.manual_seed(85)
    m = NexusExpanseByteCore(dim=32, n_layers=4, n_heads=4, ffn_mult=2, max_seq_len=16,
                             dropout=0, enable_skip=False, loop_upper_passes=2)
    x = torch.randint(256, (1, 16))
    m.forward_neural(x)[0].square().mean().backward()
    assert m.loop.loop_alpha.grad.abs() > 0
    assert m.loop.think_gate.weight.grad.abs().sum() > 0
    runtime = NexusExpanseUnified(m, CompactBigram.restore(b"BG01"))
    raw, checks = snapshot_checks(runtime, snapshot_quant="int8")
    assert checks["exact_state"]
    restored = NexusExpanseUnified.restore(raw)
    assert raw == restored.snapshot(snapshot_quant="int8")
    for k in range(1, 16):
        assert torch.equal(restored.backbone.forward_neural(x)[0][:, :k],
                           restored.backbone.forward_neural(x[:, :k])[0])
