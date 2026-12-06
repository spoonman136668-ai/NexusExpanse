import io
import random

import pytest
import torch

from benchmarks.gate17_gpu_scaling_harness import loss_for
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.nearmiss import RECOVERY_BYTES, NearMissSchedule, best_wrong, inject_slips
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified


class Proposal:
    def __init__(self):
        self.calls = 0

    def forward_neural(self, inputs):
        assert not torch.is_grad_enabled()
        self.calls += 1
        torch.rand(())
        logits = torch.zeros((*inputs.shape, 256))
        for i in range(inputs.shape[1] - 1):
            logits[:, i].scatter_(1, inputs[:, i + 1:i + 2], 100.)
            logits[:, i, 100 + i] = 10.
        return logits,


def test_slips_use_predecessor_top_wrong_byte_and_leave_clean_labels():
    batch = torch.tensor([[97] + [32] * 38, [98] + [32] * 38])
    original = batch.clone()
    keep = torch.ones_like(batch[:, :-1], dtype=torch.bool)
    keep[1, 20:] = False
    model = Proposal()
    before_rng = torch.random.get_rng_state()
    corrupted, score, count = inject_slips(model, batch, keep, 1., random.Random(83))
    assert model.calls == 1 and count == 3
    assert torch.equal(batch, original) and torch.equal(before_rng, torch.random.get_rng_state())
    assert corrupted[0, 1].item() == 100
    assert corrupted[0, RECOVERY_BYTES + 2].item() == 100 + RECOVERY_BYTES + 1
    assert corrupted[1, 1].item() == 100
    assert score.nonzero().shape[0] == keep.sum().item() - count
    assert not score[0, 0] and not score[0, RECOVERY_BYTES + 1] and not score[1, 0]
    assert score[0, 1:1 + RECOVERY_BYTES].all()
    assert score[0, RECOVERY_BYTES + 2:2 * RECOVERY_BYTES + 2].all()
    assert not score[1, 20:].any()


def test_recovery_is_stateless_and_no_eligible_site_skips_forward():
    schedule = NearMissSchedule(.15, .05, 9511)
    seq = [step for step in range(96) if schedule.for_step(step) is not None]
    resumed = [step for step in range(40, 96) if schedule.for_step(step) is not None]
    assert resumed == [step for step in seq if step >= 40] and seq
    assert NearMissSchedule().for_step(0) is None
    assert NearMissSchedule(1.0, 0.0).for_step(0) is None
    with pytest.raises(ValueError):
        NearMissSchedule(.15, float("nan"))
    model = Proposal()
    short = torch.tensor([[97, 32, 98, 32, 99]])
    keep = torch.ones_like(short[:, :-1], dtype=torch.bool)
    new, score, count = inject_slips(model, short, keep, 1., random.Random(83))
    assert model.calls == count == 0 and score is keep
    assert torch.equal(new, short[:, :-1])
    assert best_wrong(torch.zeros(1, 256), torch.tensor([0])).item() == 1


def test_loss_uses_corrupted_inputs_but_clean_following_labels():
    batch = torch.tensor([[97] + [32] * 16])
    original = batch.clone()
    keep = torch.ones_like(batch[:, 1:], dtype=torch.bool)
    used, mask, _ = inject_slips(Proposal(), batch, keep, 1., random.Random(83))

    class Model:
        training = True

        def forward_neural(self, inputs):
            assert torch.equal(inputs, used)
            logits = torch.zeros((*inputs.shape, 256))
            logits[:, :, 32] = 1.2
            return logits,

    expected = torch.nn.functional.cross_entropy(torch.tensor([[1.2] + [0.] * 255]), torch.tensor([0]))
    actual = loss_for(Model(), batch, mask, "fp32", torch.device("cpu"), inputs=used)
    assert torch.allclose(actual, expected) and torch.equal(batch, original)


def test_boundary_archive_has_no_recovery_state_and_replays_exactly():
    model = NexusExpanseByteCore(n_layers=4, dim=32, n_heads=4, ffn_mult=2, ffn_kind="dense",
                                max_seq_len=16, dropout=0, enable_skip=False, boundary_upper_start=2)
    runtime = NexusExpanseUnified(model, CompactBigram.restore(b"BG01"))
    raw, report = snapshot_checks(runtime, snapshot_quant="int8")
    initial = torch.load(io.BytesIO(raw), weights_only=True)
    assert report["exact_state"] and not any(report["parity"].values())
    assert not any("nearmiss" in key for key in initial["backbone"])
    assert not any("nearmiss" in key for key in initial["config"])
    ordinary = NexusExpanseUnified.restore(raw)
    fast = NexusExpanseUnified.restore(raw, fast_decode=True, fast_kv_cache=True)
    for byte in bytes(range(24)) + b"\xff\x00":
        assert torch.equal(ordinary.step(byte, adapt=False).mixed, fast.step(byte, adapt=False).mixed)
    assert ordinary.stream.tensor_bytes == fast.stream.tensor_bytes
    assert ordinary.snapshot(snapshot_quant="int8") == fast.snapshot(snapshot_quant="int8")
