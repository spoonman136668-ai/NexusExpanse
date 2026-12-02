import pytest
import torch
import subprocess
import sys
import json
from pathlib import Path
from benchmarks.gate17_gpu_scaling_harness import cosine_lr
from nexus_expanse.verified_search import VerifiedByteSearch
ROOT=Path(__file__).resolve().parents[1]

def train_cli(*args):
    call = subprocess.run([sys.executable, "-m", "nexus_expanse.cli", "train", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert call.returncode == 0, call.stdout + call.stderr


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_mtp_resume_and_export(tmp_path, optimizer):
    train, evaluation = tmp_path / "train.bin", tmp_path / "eval.bin"
    train.write_bytes(b"def twice(x):\n    return x + x\n" * 10)
    evaluation.write_bytes(b"def cube(x):\n    return x * x * x\n" * 8)
    common = ["--device", "cpu", "--train-file", train, "--eval-file", evaluation,
              "--skill-backbone", "--dim", 32, "--context", 16, "--epochs", 2,
              "--steps-per-epoch", 2, "--batch-per-domain", 1, "--eval-blocks", 1,
              "--optimizer", optimizer, "--mtp-horizon", 4, "--muon-lr", 0.015, "--muon-momentum", 0.9,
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
    assert a["identity"] == b["identity"] and b["identity"]["mtp_horizon"] == 4
    assert b["identity"]["mtp_weight"] == 0.25
    assert a["final_hash"] == b["final_hash"]
    assert [epoch["sha256"] for epoch in a["epochs"]] == [epoch["sha256"] for epoch in b["epochs"]]
    assert (resumed / "gate17-epoch-01.pruned.json").is_file()
    assert not (resumed / "gate17-epoch-01.pt").exists()
    assert a["donor_forward_calls"] == b["donor_forward_calls"] == 0
    for group, rate in (("learning_rates", 0.003),):
        rates = [lr for epoch in b["epochs"] for lr in epoch["telemetry"][group]]
        assert rates == [cosine_lr(step, 4, rate) for step in range(1, 5)]
    assert direct_pt.read_bytes() == resumed_pt.read_bytes()
    outputs = [VerifiedByteSearch(path.read_bytes()).forecast_trace(b"abc", bytes(range(20)))
               for path in (direct_pt, resumed_pt)]
    assert torch.equal(outputs[0], outputs[1])
