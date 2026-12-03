"""Top-loss geometry and optimizer dispatch through the native training CLI."""

import json
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from benchmarks import gate17_gpu_scaling_harness as gate
from nexus_expanse import cli
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.muon import MuonAdamW
from nexus_expanse.unified import NexusExpanseUnified


def test_exact_rowwise_mask_padding_ties_and_empty_rows():
    values = torch.tensor([[3., 1., 4., 2., 100.], [2., 2., 2., 8., 90.], [1., 2., 3., 4., 5.]])
    keep = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    selected = gate.top_loss_mask(values, keep, .5)
    assert selected.tolist() == [[True, False, True, False, False],
                                 [True, True, False, False, False],
                                 [False, False, False, False, False]]
    assert not torch.isnan(values.masked_select(selected)).any()


def test_hard_byte_cross_entropy_gradient_and_full_eval():
    logits = torch.tensor([[[5., 0.], [0., 0.], [-5., 0.], [3., 0.]]], requires_grad=True)

    class Model:
        training = True

        def forward_neural(self, _):
            return (logits,)

    model = Model()
    batch = torch.zeros((1, 5), dtype=torch.long)
    keep = torch.tensor([[True, True, True, False]])
    cpu = torch.device("cpu")
    loss = gate.loss_for(model, batch, keep, "fp32", cpu, loss_top_k_frac=.5)
    expected = F.cross_entropy(logits[:, 1:3].reshape(2, 2), torch.zeros(2, dtype=torch.long))
    assert torch.equal(loss, expected)
    loss.backward()
    assert not logits.grad[0, 0].any() and not logits.grad[0, 3].any()
    assert logits.grad[0, 1:3].abs().sum() > 0
    model.training = False
    assert torch.equal(gate.loss_for(model, batch, keep, "fp32", cpu, loss_top_k_frac=.5),
                       gate.loss_for(model, batch, keep, "fp32", cpu))


def test_cli_fused_options_bind_only_the_adamw_group(monkeypatch):
    args = cli.parser().parse_args(["train", "--train-file", "fit", "--directory", "run",
                                   "--fused-adamw", "--loss-top-k-frac", ".6"])
    assert args.fused_adamw and args.loss_top_k_frac == .6
    for invalid in ("0", "-.02", "1.01", "nan", "inf"):
        with pytest.raises(SystemExit):
            cli.parser().parse_args(["train", "--train-file", "fit", "--directory", "run",
                                     "--loss-top-k-frac", invalid])
    assert gate.adamw_options(False, torch.device("cuda")) == {}
    assert gate.adamw_options(True, torch.device("cpu")) == {}
    kwargs = gate.adamw_options(True, torch.device("cuda"))
    assert kwargs == {"fused": True}
    model = NexusExpanseByteCore(n_layers=1, dim=32, n_heads=4, ffn_mult=2, ffn_kind="dense")
    original = torch.optim.AdamW
    forwarded = []

    def adamw(parameters, **options):
        forwarded.append(options)
        return original(parameters, **{key: value for key, value in options.items() if key != "fused"})

    monkeypatch.setattr(torch.optim, "AdamW", adamw)
    MuonAdamW(model, lr=.003, muon_lr=.02, momentum=.9, **kwargs)
    assert forwarded[0]["fused"] is True


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_fused_cpu_fallback_and_top_loss_resume(tmp_path, optimizer):
    fit, held = tmp_path / "fit", tmp_path / "held"
    fit.write_bytes(b"boilerplate followed by useful structure\n" * 9)
    held.write_bytes(b"new fact with equivalent shape\n" * 6)
    direct, resumed = tmp_path / "direct", tmp_path / "resumed"
    first, second = tmp_path / "direct.pt", tmp_path / "resumed.pt"
    common = ("--device", "cpu", "--train-file", fit, "--eval-file", held, "--context", 16,
              "--epochs", 2, "--steps-per-epoch", 2, "--batch-per-domain", 1, "--eval-blocks", 1,
              "--dim", 32, "--skill-backbone", "--optimizer", optimizer, "--fused-adamw",
              "--loss-top-k-frac", .5, "--grad-accum", 2, "--grad-checkpoint",
              "--lr-schedule", "wsd", "--ema-decay", .98, "--vicreg-weight", .01)

    def invoke(*extra):
        return subprocess.run([sys.executable, "-m", "nexus_expanse.cli", "train", *map(str, common + extra)],
                              cwd=gate.ROOT, check=True, capture_output=True, text=True, timeout=120)

    run = invoke("--directory", direct, "--epoch-limit", 2, "--save-snapshot", first, "--snapshot-quant", "int8")
    assert "warning: --fused-adamw requires CUDA, using standard AdamW" in run.stderr
    invoke("--directory", resumed)
    invoke("--directory", resumed, "--until-complete", "--save-snapshot", second, "--snapshot-quant", "int8")
    assert first.read_bytes() == second.read_bytes()
    a, b = [json.loads((directory / "gate17.json").read_bytes()) for directory in (direct, resumed)]
    assert a["checkpoint_sha256"] == b["checkpoint_sha256"]
    assert [row["sha256"] for row in a["epochs"]] == [row["sha256"] for row in b["epochs"]]
    assert a["identity"]["fused_adamw_requested"] is True and a["identity"]["fused_adamw"] is False
    assert a["identity"]["loss_top_k_frac"] == .5 and a["donor_forward_calls"] == 0
    assert NexusExpanseUnified.restore(first.read_bytes()).snapshot(snapshot_quant="int8") == first.read_bytes()
