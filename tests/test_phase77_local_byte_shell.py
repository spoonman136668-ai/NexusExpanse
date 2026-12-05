import json

import pytest
import torch

from nexus_expanse.boundary_compute import boundary_mask
from nexus_expanse.cli import default_model, main
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.entropy_branching import fork_runtime
from nexus_expanse.local_byte_shell import LocalByteBlock
from nexus_expanse.unified import NexusExpanseUnified


def shell(**options):
    return NexusExpanseByteCore(dim=32, n_heads=4, n_layers=2, ffn_mult=2,
                                lower_dim=16, local_byte_shell=True, dropout=0.0,
                                max_seq_len=16, boundary_stride_cap=4, **options)


def test_always_active_layer_does_not_extract_skip_rate(monkeypatch):
    model = NexusExpanseByteCore(dim=32, enable_skip=False, dropout=0.0)
    layer = model.layers[0]
    x = torch.zeros(1, 4, 32)
    monkeypatch.setattr(layer.ffn, "forward", lambda h, **_: (h, None, h[..., 0].bool()))
    with monkeypatch.context() as patch:
        def forbid_item(_tensor):
            raise AssertionError("unused skip statistics must not synchronize")

        patch.setattr(torch.Tensor, "item", forbid_item)
        assert layer(x, None, model.out_norm, model.readout_weight, valid_length=4)[2] == 0.0


@pytest.mark.parametrize("kernel", [1, 5, 8])
def test_local_block_is_left_padded_and_streams_the_same_window(kernel):
    block = LocalByteBlock(12, kernel).eval()
    raw = torch.randn(1, 21, 12)
    with torch.inference_mode():
        full = block(raw)
        # Fast vectorized training and scalar inference may round differently.
        ring = raw.new_zeros(kernel - 1, raw.shape[-1])
        cached = torch.stack([block.step(raw[:, t], ring, t)[0] for t in range(raw.shape[1])])[None]
        torch.testing.assert_close(full, cached, atol=1e-6, rtol=1e-6)
        changed = raw.clone()
        changed[:, 10:] = 0
        torch.testing.assert_close(full[:, :10], block(changed)[:, :10], rtol=0, atol=0)


def test_training_routes_all_attention_to_boundary_and_trains_the_shell():
    model = shell(use_sdpa=False, enable_skip=False)
    raw = torch.tensor([list(b"longabcd .uvwxyq"), list(b"longabcd .uvwxyq")])
    bound = int(boundary_mask(raw, 4).sum(-1).max())
    seen = []
    handles = [layer.attn_norm.register_forward_pre_hook(lambda _module, args: seen.append(args[0].shape[1]))
               for layer in model.layers]
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, hidden, aux, skipped = model.forward_neural(raw, raw)
        (logits.float().square().mean() + aux).backward()
    finally:
        for handle in handles:
            handle.remove()
    assert model.boundary_upper_start == 0
    assert seen == [bound] * len(model.layers) and 0 < bound < raw.shape[1]
    assert hidden.shape == (2, 16, 16) and logits.shape == (2, 16, 256) and skipped == [0.0, 0.0]
    for block in (model.local_encoder, model.local_decoder):
        assert all(parameter.grad is not None and torch.count_nonzero(parameter.grad)
                   for parameter in block.parameters())


def test_shell_int8_cache_rollover_and_entropy_fork(tmp_path, capsys):
    runtime = NexusExpanseUnified(shell(), default_model().reader.counts)
    raw = runtime.snapshot(snapshot_quant="int8")
    base = NexusExpanseUnified.restore(raw)
    fast = NexusExpanseUnified.restore(raw, fast_kv_cache=True)
    assert fast.snapshot(snapshot_quant="int8") == raw
    observed = bytes(range(35))
    expected = fast.forward_neural(torch.tensor([list(observed)]))[0][0]
    assert torch.equal(expected, torch.stack([base.stream.append(byte) for byte in observed]))
    base.reset_context()
    assert torch.equal(base.prefill(observed).patch, expected[-1].double().softmax(0))
    assert all(hist.shape == (4, 16) for hist in base.stream.local_history)
    fork = fork_runtime(base, adapt=False)
    cursor = base.snapshot(snapshot_quant="int8")
    restored = NexusExpanseUnified.restore(cursor, fast_kv_cache=True)
    assert restored.snapshot(snapshot_quant="int8") == cursor
    for byte in b"\x80. fork/\x00":
        forecast = base.step(byte, adapt=False)
        assert torch.equal(forecast.mixed, restored.step(byte, adapt=False).mixed)
        assert torch.equal(forecast.patch, fork.step(byte, adapt=False).patch)
    file = tmp_path / "shell.pt"
    file.write_bytes(raw)
    main(["verify", "--snapshot", str(file)])
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "PASS" and report["exact_state"] and report["donor_forward_calls"] == 0
    assert all(value == 0.0 for value in report["parity"].values())
    main(["search-verified", "--snapshot", str(file), "--prompt-text", "look up:\n2+2=",
          "--verifier", "arithmetic", "--max-bytes", "3", "--candidates", "2", "--fast-kv-cache",
          "--entropy-branching", "--branch-entropy-threshold", "0"])
    search = json.loads(capsys.readouterr().out)
    assert search["branching"]["kv_forks"] == 1 and search["donor_forward_calls"] == 0


@pytest.mark.parametrize("options", [
    {"boundary_upper_start": 1, "local_byte_shell": True},
    {"local_conv_kernel": 7},
    {"local_byte_shell": True, "local_conv_kernel": 0},
    {"local_byte_shell": True, "lower_heads": 2},
])
def test_shell_rejects_conflicting_options(options):
    with pytest.raises(ValueError, match="shell|kernel"):
        NexusExpanseByteCore(**options)
