"""Frozen-weight, optimizer ownership, and CLI resume checks."""

import json

import pytest
import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.phase13_warmstart_train import cli
from nexus_expanse.verified_search import VerifiedByteSearch

CPU = torch.device("cpu")


@pytest.mark.parametrize("count", [-1, 2, 3])
def test_freeze_rejects_counts_outside_model_depth(count):
    model = scaling.model_for(scaling.SMOKE, "causal_attention_skill", CPU)
    with pytest.raises(ValueError, match="model depth"):
        scaling.freeze_lower_layers(model, count)


@pytest.mark.parametrize("name", ["adamw", "muon"])
def test_frozen_parameters_are_absent_from_optimizer_and_do_not_drift(name):
    geometry = scaling.Geometry(417, 32, 16, 1, 1, 1, 1, grad_checkpoint=True)
    raw = bytes(range(34))
    batch, keep, _ = scaling.make_batch([(raw, 0), (raw, 1)], geometry.context, CPU)
    bytes_by_count = []
    for count in (0, 1):
        model = scaling.model_for(geometry, "causal_attention_skill", CPU)
        initial = {key: value.detach().clone() for key, value in model.named_parameters()}
        frozen = scaling.freeze_lower_layers(model, count)
        opt, parts = scaling.training_optimizer(model, name=name, lr=0.003, exclude_frozen=count > 0)
        members = {p for part, _ in parts for group in part.param_groups for p in group["params"]}
        assert members == {p for p in model.parameters() if p.requires_grad}
        loss = scaling.loss_for(model, batch, keep, "fp32", CPU)
        scaling.update(model, opt, loss)
        assert model.emb.weight.grad is not None
        assert model.layers[1].attn.in_proj_weight.grad is not None
        assert not torch.equal(model.layers[1].attn.in_proj_weight, initial["layers.1.attn.in_proj_weight"])
        if count:
            assert all(p.grad is None for p in frozen.parameters())
            for key, param in model.named_parameters():
                if key.startswith("layers.0."):
                    assert torch.equal(param, initial[key])
                    assert float((param - initial[key]).abs().max()) == 0.0
        else:
            assert frozen is None
        bytes_by_count.append(sum(value.numel() * value.element_size() for part, _ in parts
                                  for state in part.state.values() for value in state.values()
                                  if isinstance(value, torch.Tensor)))
    assert 0 < bytes_by_count[1] < bytes_by_count[0]


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_warm_frozen_cli_resumes_exactly_with_vicreg_accumulation_and_checkpointing(tmp_path, optimizer):
    train, evaluation, init = (tmp_path / name for name in ("train.bin", "eval.bin", "init.pt"))
    train.write_bytes(b"def twice(x):\n    return x + x\n" * 10)
    evaluation.write_bytes(b"def cube(x):\n    return x * x * x\n" * 8)
    geometry = scaling.Geometry(418, 32, 16, 2, 2, 1, 1)
    model = scaling.model_for(geometry, "causal_attention_skill", CPU)
    unified = scaling.build_unified(model.eval(), {scaling.STREAM: train.read_bytes()})
    init.write_bytes(unified.snapshot())
    initial = {key: value.clone() for key, value in unified.backbone.state_dict().items()}
    common = ("train", "--train-file", train, "--eval-file", evaluation, "--init-snapshot", init,
              "--device", "cpu", "--optimizer", optimizer, "--freeze-lower-layers", 1,
              "--epochs", 2, "--steps-per-epoch", 2, "--batch-per-domain", 1, "--eval-blocks", 1,
              "--grad-accum", 2, "--grad-checkpoint", "--vicreg-weight", 0.01,
              "--lr-schedule", "cosine", "--keep-last-checkpoint")
    full, restarted = tmp_path / "full", tmp_path / "restarted"
    snapshot, resumed = tmp_path / "full.pt", tmp_path / "resume.pt"
    cli(*common, "--directory", full, "--epoch-limit", 2, "--save-snapshot", snapshot, "--snapshot-quant", "int8")
    cli(*common, "--directory", restarted)
    cli(*common, "--directory", restarted, "--until-complete", "--save-snapshot", resumed, "--snapshot-quant", "int8")
    a, b = (json.loads((root / "gate17.json").read_bytes()) for root in (full, restarted))
    assert a["identity"] == b["identity"] and b["identity"]["freeze_lower_layers"] == 1
    assert all(report["donor_forward_calls"] == 0 for report in (a, b))
    assert [e["sha256"] for e in a["epochs"]] == [e["sha256"] for e in b["epochs"]]
    assert (restarted / "gate17-epoch-01.pruned.json").is_file()
    trained = torch.load(full / "gate17-final.pt", weights_only=True)
    frozen = {key: value for key, value in trained.items() if key.startswith("layers.0.")}
    assert all(torch.equal(value, initial[key]) for key, value in frozen.items())
    assert not torch.equal(trained["layers.1.attn.in_proj_weight"], initial["layers.1.attn.in_proj_weight"])
    assert len({e["telemetry"]["frozen_lower_layers_sha256"] for e in b["epochs"]}) == 1
    assert a["final_hash"] == b["final_hash"]
    assert snapshot.read_bytes() == resumed.read_bytes()
    traces = [VerifiedByteSearch(path.read_bytes()).forecast_trace(b"abc", bytes(range(256)))
              for path in (snapshot, resumed)]
    assert traces[0].shape == (257, 256)
    assert torch.equal(traces[0].view(torch.int64), traces[1].view(torch.int64))
