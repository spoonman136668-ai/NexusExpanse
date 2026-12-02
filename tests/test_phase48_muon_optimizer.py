"""Muon numerics, parameter ownership, and the resumable train CLI."""

from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from benchmarks.gate17_gpu_scaling_harness import cosine_lr
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.muon import Muon, newton_schulz5, partition
from nexus_expanse.verified_search import VerifiedByteSearch

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows, cols", [(4, 4), (8, 4), (4, 8)])
def test_newton_schulz_is_finite_and_approximately_orthogonal(dtype, rows, cols):
    matrix = torch.eye(rows, cols, dtype=dtype)
    diagonal = matrix.diagonal()
    diagonal.copy_(torch.linspace(0.75, 1.25, len(diagonal)).to(dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = newton_schulz5(matrix)
    assert result.dtype == torch.float32 and torch.isfinite(result).all()
    assert torch.equal(result, newton_schulz5(matrix))
    singular_values = torch.linalg.svdvals(result)
    assert singular_values.min() >= 0.65 and singular_values.max() <= 1.25
    assert not newton_schulz5(torch.zeros_like(matrix)).any()
    extreme = matrix.float() * 1e37
    assert torch.isfinite(newton_schulz5(extreme)).all()


@pytest.mark.parametrize("backbone", ["dense", "monarch"])
def test_parameter_partition_is_disjoint_and_keeps_embeddings_and_head_in_adamw(backbone):
    model = NexusExpanseByteCore(dim=32, n_layers=2, ffn_kind=backbone, untied_readout=backbone == "dense")
    muon, adamw = map(set, partition(model))
    assert muon.isdisjoint(adamw)
    assert muon | adamw == set(model.parameters())
    assert {model.emb.weight, model.pos_emb.weight, model.readout_weight} <= adamw
    assert all(p in adamw for p in model.parameters() if p.ndim != 2)
    for layer in model.layers:
        assert {layer.attn.in_proj_weight, layer.attn.out_proj.weight} <= muon
        if backbone == "dense":
            assert {layer.ffn.fc1.weight, layer.ffn.fc2.weight} <= muon
        else:
            assert {layer.ffn.fc1.b1, layer.ffn.fc2.b2} <= adamw


def test_bf16_momentum_stays_fp32_after_checkpoint_restore():
    param = torch.nn.Parameter(torch.ones((4, 2), dtype=torch.bfloat16))
    optimizer = Muon([param])
    gradients = [torch.arange(8, dtype=torch.bfloat16).view(4, 2) * factor for factor in (0.0625, -0.125)]
    param.grad = gradients[0]
    optimizer.step()
    data = BytesIO()
    torch.save(optimizer.state_dict(), data)
    restarted = torch.nn.Parameter(param.detach().clone())
    cold = Muon([restarted])
    cold.load_state_dict(torch.load(BytesIO(data.getvalue()), weights_only=True))
    for weight, opt in ((param, optimizer), (restarted, cold)):
        weight.grad = gradients[1]
        opt.step()
        assert opt.state[weight]["step"] == 2
        assert opt.state[weight]["momentum_buffer"].dtype == torch.float32
    assert torch.equal(param, restarted)
    assert torch.equal(optimizer.state[param]["momentum_buffer"], cold.state[restarted]["momentum_buffer"])


def test_muon_step_uses_shape_scaling_and_decoupled_decay():
    weight = torch.nn.Parameter(torch.ones((4, 2)))
    grad = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    weight.grad = grad.clone()
    optimizer = Muon([weight], lr=0.125, momentum=0.0, weight_decay=0.1)
    expected = weight.detach().clone().mul_(1.0 - 0.125 * 0.1)
    expected.add_(newton_schulz5(grad), alpha=-0.125 * (2.0 ** 0.5))
    optimizer.step()
    assert torch.equal(weight, expected)
    assert set(optimizer.state[weight]) == {"step", "momentum_buffer"}


def train_cli(*args):
    call = subprocess.run([sys.executable, "-m", "nexus_expanse.cli", "train", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert call.returncode == 0, call.stdout + call.stderr


def test_muon_cli_resume_with_pruning_cosine_accumulation_vicreg_and_int8(tmp_path):
    train, evaluation = tmp_path / "train.bin", tmp_path / "eval.bin"
    train.write_bytes(b"def twice(x):\n    return x + x\n" * 10)
    evaluation.write_bytes(b"def cube(x):\n    return x * x * x\n" * 8)
    common = ["--device", "cpu", "--train-file", train, "--eval-file", evaluation,
              "--skill-backbone", "--dim", 32, "--context", 16, "--epochs", 2,
              "--steps-per-epoch", 2, "--batch-per-domain", 1, "--eval-blocks", 1,
              "--optimizer", "muon", "--muon-lr", 0.015, "--muon-momentum", 0.9,
              "--lr-schedule", "cosine", "--grad-accum", 2, "--grad-checkpoint",
              "--vicreg-weight", 0.01, "--keep-last-checkpoint"]
    direct, resumed = tmp_path / "direct", tmp_path / "resumed"
    direct_pt, resumed_pt = tmp_path / "direct.pt", tmp_path / "resumed.pt"
    train_cli(*common, "--directory", direct, "--epoch-limit", 2,
              "--snapshot-quant", "int8", "--save-snapshot", direct_pt)
    train_cli(*common, "--directory", resumed)
    train_cli(*common, "--directory", resumed, "--until-complete",
              "--snapshot-quant", "int8", "--save-snapshot", resumed_pt)
    a, b = (json.loads((run / "gate17.json").read_bytes()) for run in (direct, resumed))
    assert a["identity"] == b["identity"] and b["identity"]["optimizer"] == "muon"
    assert b["identity"]["muon_lr"] == 0.015 and b["identity"]["muon_momentum"] == 0.9
    assert a["final_hash"] == b["final_hash"]
    assert [epoch["sha256"] for epoch in a["epochs"]] == [epoch["sha256"] for epoch in b["epochs"]]
    assert (resumed / "gate17-epoch-01.pruned.json").is_file()
    assert not (resumed / "gate17-epoch-01.pt").exists()
    assert a["donor_forward_calls"] == b["donor_forward_calls"] == 0
    for group, rate in (("learning_rates", 0.003), ("muon_learning_rates", 0.015)):
        rates = [lr for epoch in b["epochs"] for lr in epoch["telemetry"][group]]
        assert rates == [cosine_lr(step, 4, rate) for step in range(1, 5)]
    assert direct_pt.read_bytes() == resumed_pt.read_bytes()
    outputs = [VerifiedByteSearch(path.read_bytes()).forecast_trace(b"abc", bytes(range(20)))
               for path in (direct_pt, resumed_pt)]
    assert torch.equal(outputs[0], outputs[1])
