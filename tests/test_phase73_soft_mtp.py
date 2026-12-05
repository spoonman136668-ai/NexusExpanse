import json
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from benchmarks.gate17_gpu_scaling_harness import loss_for
from nexus_expanse.cli import default_model, parser
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.soft_mtp import auxiliary_loss
from nexus_expanse.unified import NexusExpanseUnified


def model(horizon=3, mode="soft"):
    torch.manual_seed(73)
    return NexusExpanseByteCore(dim=32, lower_dim=24, n_heads=4, n_layers=2, boundary_upper_start=1,
                               boundary_stride_cap=4, ffn_mult=2, dropout=0, enable_skip=False,
                               max_seq_len=16, soft_mtp_horizon=horizon, soft_mtp_mode=mode)


def test_soft_routes_exact_kl_to_features_and_hard_ce_to_readout():
    active = model()
    h = torch.randn(2, 6, 24, requires_grad=True)
    reference = torch.randn(2, 6, 256, requires_grad=True)
    target = torch.randint(0, 256, (2, 6))
    keep = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    soft = auxiliary_loss(active, h, reference, target, keep, reduction="sum")
    weight = active.readout_weight
    actual_h, actual_w, teacher = torch.autograd.grad(soft, (h, weight, reference), allow_unused=True)
    expected = []
    for shift, project in enumerate(active.mtp_proj, 1):
        hidden = h[:, :-shift] + project(h[:, :-shift])
        logits = F.linear(hidden, weight.detach())
        kl = F.kl_div(logits.log_softmax(-1), reference[:, shift:].detach().softmax(-1), reduction="none")
        expected.append((kl.sum(-1) * keep[:, shift:]).sum())
    expected_h, = torch.autograd.grad(sum(expected) * 0.15, h)
    active.soft_mtp_mode = "hard"
    hard = auxiliary_loss(active, h, reference, target, keep, reduction="sum")
    expected_w, = torch.autograd.grad(hard, weight)
    torch.testing.assert_close(actual_h, expected_h, atol=2e-6, rtol=1e-5)
    assert teacher is None and torch.equal(actual_w, expected_w) and torch.equal(soft, hard)
    assert torch.count_nonzero(actual_h[0, 2:]) == 0


def test_inactive_logits_initialization_and_short_padded_training():
    base, active = model(horizon=1), model()
    assert all(torch.equal(value, active.state_dict()[key]) for key, value in base.state_dict().items())
    assert base.mtp_proj is None
    batch = torch.tensor([[0, 255, 1, 0, 0, 0], [97, 10, 32, 5, 0, 0]])
    keep = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0]], dtype=torch.bool)
    device = torch.device("cpu")
    loss = loss_for(active, batch, keep, "bf16", device)
    loss.backward()
    assert loss.isfinite()
    assert all(project[1].weight.grad is not None and project[1].weight.grad.isfinite().all()
               for project in active.mtp_proj)
    assert active.mtp_proj[0][1].weight.grad.abs().max() > 0
    args = parser().parse_args(["train", "--directory", "out", "--train-file", "fit"])
    assert (args.soft_mtp_horizon, args.soft_mtp_weight, args.soft_mtp_mode) == (1, 0.3, "soft")


@pytest.mark.parametrize("prefix_length", [1, 14, 15, 16, 28])
@pytest.mark.parametrize("accepted", [1, 3])
@torch.inference_mode()
def test_block_cache_can_commit_any_prefix_without_changing_logits(prefix_length, accepted):
    active = model().eval()
    first, second = (active.new_kv_cache(fast_kv_cache=enabled) for enabled in (False, True))
    prefix = (b"raw byte set\x00\xff." * 3)[:prefix_length]
    draft = b" x!"
    first.rebuild(prefix)
    second.rebuild(prefix)
    scores, commit = first.forward_block(draft)
    expected = [second.append(byte) for byte in draft]
    assert all(torch.equal(a, b) for a, b in zip(scores, expected, strict=True))
    assert first.position == prefix_length
    commit(accepted)
    second.rebuild(prefix + draft[:accepted])
    for byte in b"next.\x00\xff":
        assert torch.equal(first.append(byte), second.append(byte))
        assert torch.equal(first.last_hidden, second.last_hidden)


def test_cli_exports_and_verifies_speculation(tmp_path):
    fit, check = tmp_path / "fit.bin", tmp_path / "check.bin"
    fit.write_bytes("A cedar shades the marsh.\n".encode() * 10)
    check.write_bytes("A maple shades the canyon.\n".encode() * 10)
    path = tmp_path / "mtp.pt"
    cli = [sys.executable, "-m", "nexus_expanse.cli"]
    command = [*cli, "train", "--train-file", str(fit), "--eval-file", str(check),
               "--directory", str(tmp_path / "run"), "--device", "cpu", "--use-sdpa",
               "--context", "8", "--dim", "32", "--layers", "2", "--steps-per-epoch", "2",
               "--batch-per-domain", "2", "--eval-blocks", "2", "--epochs", "1",
               "--boundary-upper-start", "1", "--lower-dim", "24", "--soft-mtp-horizon", "3",
               "--save-snapshot", str(path), "--snapshot-quant", "int8"]
    subprocess.run(command, check=True, capture_output=True, text=True)
    raw = path.read_bytes()
    active = NexusExpanseUnified.restore(raw, fast_kv_cache=True)
    assert active.backbone.soft_mtp_horizon == 3
    assert active.snapshot(snapshot_quant="int8") == raw
    invoke = [*cli, "generate", "--snapshot", str(path), "--prompt-text", "A café. " * 3,
              "--max-bytes", "13", "--repetition-penalty", "1.4"]
    a = json.loads(subprocess.check_output(invoke))
    b = json.loads(subprocess.check_output([*invoke, "--speculative-mtp", "--fast-kv-cache"]))
    assert a["generated_hex"] == b["generated_hex"]
    assert b["speculative_mtp"]["accepted_bytes"] == 13
    assert b["donor_forward_calls"] == 0


def test_repeat_draft_can_accept_a_full_block():
    from nexus_expanse.soft_mtp import speculative_continuation

    network = model()
    with torch.no_grad():
        for param in network.parameters():
            param.zero_()
        network.emb.weight[97, 0] = 8
        network.out_norm.weight.fill_(1)
    active = NexusExpanseUnified(network, default_model().reader.counts)
    active.no_episodic = True
    forecast = active.prefill(b"a")
    output, report = speculative_continuation(active, forecast, 20, lambda p, _: int(p.argmax()))
    assert output == b"a" * 20
    assert report["verification_blocks"] == 7
    assert report["mean_accepted_bytes_per_forward"] == 20 / 7
