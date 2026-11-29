"""Offline checks for the training objective and larger standalone skills."""

from contextlib import contextmanager
import hashlib
import json
import shutil

import pytest
import torch
import torch.nn.functional as F

from benchmarks import gate17_gpu_scaling_harness as gate
from nexus_expanse import cli
from nexus_expanse import shard_stream_assimilation as shards
from nexus_expanse.checkpoint_transport import CorrectedLinear
from nexus_expanse.donor_cache_io import GPT2_BYTES
from nexus_expanse.vicreg import VICReg, forward_with_pre_norm
from nexus_expanse.weight_editing import exact_skill_receipt, prefix_diff, restore_skill, verify_skill


@pytest.fixture(autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


def test_vicreg_matches_covariance_reference_and_excludes_padding():
    features = torch.tensor([[[0., 0.], [2., 2.], [99., 172.]]], requires_grad=True)
    valid = torch.tensor([[True, True, False]])
    assert VICReg(0.5, 1.0, 0.25).penalty(features, valid).item() == 0.5
    constant = torch.zeros((1, 2, 2))
    assert VICReg(0.5).penalty(constant, valid[:, :2]).item() == pytest.approx(0.495)
    VICReg(0.5).penalty(features, valid).backward()
    assert torch.count_nonzero(features.grad[0, :2]) and not features.grad[0, 2].any()


@pytest.mark.parametrize("attr", ["weight", "var_weight", "cov_weight"])
@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_invalid_vicreg_weights(attr, value):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        VICReg(**{attr: value})


def test_disabled_vicreg_keeps_original_loss_gradients_and_eval(monkeypatch):
    device = torch.device("cpu")
    geometry = gate.Geometry(29, 32, 16, 1, 1, 1, 1)
    model = gate.model_for(geometry, "causal_attention_skill", device, use_sdpa=True)
    batch, keep, _ = gate.make_batch([(bytes(range(17)), 0)], geometry.context, device)
    logits = model.forward_neural(batch[:, :-1])[0]
    ref = F.cross_entropy(logits[keep], batch[:, 1:][keep])
    ref.backward()
    expected = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    def forbidden(*args):
        pytest.fail("VICReg captured features on an inactive path")

    monkeypatch.setattr(gate, "forward_with_pre_norm", forbidden)
    loss = gate.loss_for(model, batch, keep, "fp32", device, vicreg=VICReg())
    loss.backward()
    assert torch.equal(loss, ref)
    assert all(torch.equal(p.grad, expected[name]) for name, p in model.named_parameters() if p.grad is not None)
    model.eval()
    assert torch.equal(gate.loss_for(model, batch, keep, "fp32", device, vicreg=VICReg(0.05)),
                       gate.loss_for(model, batch, keep, "fp32", device))


@pytest.mark.parametrize("backbone", ["causal_attention_skill", "causal_attention_monarch", "hybrid", "delta"])
def test_active_vicreg_uses_pre_norm_features_and_backpropagates(backbone):
    device = torch.device("cpu")
    geometry = gate.Geometry(29, 32, 16, 1, 1, 1, 1, grad_checkpoint=True)
    options = {}
    if backbone == "delta":
        options["snapshot_architecture"] = dict(kind="delta", config=dict(dim=32, n_layers=2, n_heads=4, ffn_mult=2))
    model = gate.model_for(geometry, backbone, device, **options)
    batch, mask, _ = gate.make_batch([(bytes(range(17)), 0), (b"partial batch", 0)], 16, device)
    outputs, hidden = forward_with_pre_norm(model, batch[:, :-1])
    assert torch.equal(model.out_norm(hidden), outputs[1])
    cfg = VICReg(0.05)
    loss = gate.loss_for(model, batch, mask, "bf16", device, vicreg=cfg, reduction="sum")
    raw = gate.loss_for(model, batch, mask, "bf16", device, reduction="sum")
    assert loss > raw and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(model.emb.weight.grad).all() and not model.out_norm._forward_pre_hooks


def make_shards(directory, width, depth):
    directory.mkdir()
    rng = torch.Generator().manual_seed(2901 + width)
    vocab = dict(GPT2_BYTES)
    for i in range(256):
        token = f"q{i:03d}"
        vocab[token] = len(vocab)
    tensors = {}

    def write(name, values):
        torch.save(values, directory / name)
        tensors.update(dict.fromkeys(values, name))

    def random(*shape):
        return (torch.randn(shape, generator=rng) * 0.05).bfloat16()

    write("embed.safetensors", {"model.embed_tokens.weight": random(len(vocab), width)})
    for index in range(depth):
        stem = f"model.layers.{index}."
        write(f"layer-{index}.safetensors", {
            stem + "self_attn.v_proj.weight": random(width, width),
            stem + "self_attn.o_proj.weight": random(width, width),
            stem + "mlp.up_proj.weight": random(12, width),
            stem + "mlp.down_proj.weight": random(width, 12),
        })
    (directory / shards.HF_INDEX).write_text(json.dumps({"weight_map": tensors}), encoding="utf-8")
    (directory / shards.HF_TOKENIZER).write_text(json.dumps({
        "decoder": {"type": "ByteLevel"}, "model": {"type": "BPE", "vocab": vocab},
    }), encoding="utf-8")
    return set(tensors.values())


@pytest.mark.parametrize("approximate", [False, True])
def test_spectral_factors_preserve_archive_layout(approximate):
    skill = shards.make_student(2905).eval()
    ffn = skill.core.layers[0].ffn
    base = ffn.fc1
    weight = torch.randn(base.out_dim, base.in_dim, generator=torch.Generator().manual_seed(2905))
    ffn.fc1 = CorrectedLinear(base, weight, "spectral4", approximate_spectral=approximate)
    archive, receipt = verify_skill(skill)
    restored = restore_skill(archive).core.layers[0].ffn.fc1
    assert restored.left.stride() == ffn.fc1.left.stride()
    assert restored.right.stride() == ffn.fc1.right.stride()
    assert exact_skill_receipt(receipt)


@pytest.mark.parametrize(("width", "depth"), [(512, 8), (1024, 16)])
def test_scaled_int8_assimilation_streams_and_cold_verifies(tmp_path, monkeypatch, capsys, width, depth):
    donor = tmp_path / "donor"
    filenames = make_shards(donor, width, depth)
    touched, live = [], []

    def download(name, directory):
        assert not live
        assert not any(directory.parent.glob("shard-*/*.safetensors"))
        path = directory / name
        shutil.copyfile(donor / name, path)
        touched.append(name)
        return path

    @contextmanager
    def reader(path):
        assert not live
        live.append(path)
        state = torch.load(path, weights_only=True, map_location="cpu")
        try:
            yield type("Reader", (), {"get_tensor": staticmethod(state.__getitem__)})()
        finally:
            live.pop()

    monkeypatch.setattr(shards, "_hf_source", lambda _: (download, "a" * 40))
    monkeypatch.setattr(shards, "_safetensor_reader", reader)
    output = tmp_path / "skill.int8.pt"
    cli.main(["assimilate-zero-exec", "--hf-repo", "offline/local-fixture", "--out", str(output),
              "--student-dim", str(width), "--student-layers", str(depth), "--snapshot-quant", "int8"])
    receipt = json.loads(capsys.readouterr().out)
    assert touched[:2] == [shards.HF_INDEX, shards.HF_TOKENIZER]
    assert len(touched) == 2 + len(filenames) and set(touched[2:]) == filenames and not live
    assert receipt["peak_disk_shards"] == receipt["peak_loaded_shards"] == 1
    assert receipt["donor_forward_calls"] == 0 and receipt["hf_revision"] == "a" * 40
    assert receipt["student_width"] == width and receipt["selected_layers"] == depth
    assert receipt["student_heads"] == 16 and receipt["projected_layers_on_disk"]
    assert receipt["snapshot_quant"] == "int8" and receipt["status"] == "PASS"
    for name, info in receipt["shards"].items():
        assert info["sha256"] == hashlib.sha256((donor / name).read_bytes()).hexdigest()

    # Restore and verify after removing the source fixture.
    shutil.rmtree(donor)
    cli.main(["verify", "--snapshot", str(output), "--snapshot-sha256", receipt["skill_sha256"]])
    verification = json.loads(capsys.readouterr().out)
    assert verification["snapshot_kind"] == "standalone_skill" and verification["status"] == "PASS"
    assert verification["snapshot_quant"] == "int8" and verification["donor_forward_calls"] == 0
    assert verification["prefix_max_abs_diff"] == verification["round_trip_max_abs_diff"] == 0.0
    assert verification["exact_round_trip_state"] and verification["snapshot_sha256"] == receipt["skill_sha256"]
    model = restore_skill(output)
    assert len(model.core.layers) == depth and model.core.layers[0].attn.num_heads == 16
    assert model.readout.in_features == width and prefix_diff(model, seed=2902, probes=2) == 0.0
