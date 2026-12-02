"""Offline WSD boundaries, EMA math, and cold checkpoint integration."""

import json

import pytest
import torch

from nexus_expanse.training_averages import ParameterEMA, validate_wsd, wsd_multiplier
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.snapshot_io import snapshot_checks
from test_phase48_muon_optimizer import train_cli


def test_wsd_curve():
    rates = [wsd_multiplier(step, 20, .2, .25, .1) for step in range(1, 21)]
    assert rates[:4] == [.25, .5, .75, 1]
    assert rates[4:15] == [1] * 11
    assert all(a > b for a, b in zip(rates[14:], rates[15:]))
    assert rates[-1] == .1
    assert wsd_multiplier(1, 1, .05, .2, .1) == .1
    assert wsd_multiplier(1, 20, 0, .2, .1) == 1
    with pytest.raises(ValueError):
        validate_wsd(.7, .5, .1)


def test_ema_ramp_and_frozen_parameter():
    model = torch.nn.Linear(2, 1)
    model.bias.requires_grad_(False)
    ema = ParameterEMA(model, .98)
    expected = torch.zeros_like(model.weight)
    for step in range(1, 21):
        with torch.no_grad():
            model.weight.fill_(step / 2)
        ema.update()
        decay = min(.98, (step - 1) / (step + 9))
        expected = torch.lerp(expected, model.weight.detach(), 1 - decay)
        assert torch.equal(expected, ema.shadow["weight"])
    assert set(ema.shadow) == {"weight"}
    ema.apply()
    assert torch.equal(model.weight, expected)


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_wsd_ema_resume_and_export(tmp_path, optimizer):
    train, held = tmp_path / "fit", tmp_path / "held"
    train.write_bytes(b"repeatable synthetic training text\n" * 10)
    held.write_bytes(b"different held validation content\n" * 8)
    common = ("--device", "cpu", "--train-file", train, "--eval-file", held, "--skill-backbone",
              "--dim", 32, "--context", 16, "--epochs", 2, "--steps-per-epoch", 2,
              "--batch-per-domain", 1, "--eval-blocks", 1, "--optimizer", optimizer,
              "--lr-schedule", "wsd", "--ema-decay", .98, "--grad-accum", 2,
              "--grad-checkpoint", "--vicreg-weight", .01)
    direct, resumed = tmp_path / "direct", tmp_path / "resumed"
    first, second = tmp_path / "direct.pt", tmp_path / "resumed.pt"
    train_cli(*common, "--directory", direct, "--epoch-limit", 2, "--save-snapshot", first,
              "--snapshot-quant", "int8")
    train_cli(*common, "--directory", resumed)
    train_cli(*common, "--directory", resumed, "--until-complete", "--save-snapshot", second,
              "--snapshot-quant", "int8")
    assert first.read_bytes() == second.read_bytes()
    a, b = [json.loads((run / "gate17.json").read_text()) for run in (direct, resumed)]
    assert a["checkpoint_sha256"] == b["checkpoint_sha256"]
    assert [row["sha256"] for row in a["epochs"]] == [row["sha256"] for row in b["epochs"]]
    assert a["donor_forward_calls"] == b["donor_forward_calls"] == 0
    state = torch.load(direct / "gate17-epoch-02.pt", weights_only=True)
    averaged = torch.load(direct / a["checkpoint"], weights_only=True)
    assert state["ema"]["steps"] == 4
    assert all(torch.equal(averaged[name], value) for name, value in state["ema"]["shadow"].items())
    assert any(not torch.equal(state["model"][name], value) for name, value in state["ema"]["shadow"].items())
    assert averaged.keys() == state["model"].keys()
    _, checks = snapshot_checks(NexusExpanseUnified.restore(first.read_bytes()))
    assert checks["exact_state"] and not any(checks["parity"].values())
