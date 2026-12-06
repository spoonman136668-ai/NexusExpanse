import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from benchmarks.gate17_gpu_scaling_harness import dead_wire_rows
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.dead_wire import DeadWireAdamW, _lowest
from nexus_expanse.unified import NexusExpanseUnified

ANCHOR = b"The tern rose over the gravel bar and vanished."
TRAIN = b"record: an example"


def make_runtime(cut=4, lower=0, width=32, *, dense=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(79)
        native = NexusExpanseByteCore(dim=width, lower_dim=lower, n_layers=6, n_heads=4, ffn_mult=2,
                                     max_seq_len=24, boundary_upper_start=cut, dropout=0.0,
                                     ffn_kind="dense" if dense else "monarch")
    return NexusExpanseUnified(native, default_model().reader.counts)


def update(model, optimizer):
    model.train()
    data = torch.tensor([list(TRAIN)])
    optimizer.zero_grad(set_to_none=True)
    logits = model.forward_neural(data[:, :-1])[0]
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), data[:, 1:].flatten()).backward()
    for wire in optimizer.wires:
        assert torch.count_nonzero(wire.model_weight.grad[wire.locked]) == 0
    optimizer.step()


@pytest.mark.parametrize(("cut", "lower", "width"), [(-1, 0, 32), (4, 0, 32), (4, 768, 1024)])
def test_recycling_preserves_exact_locked_weights_and_native_state(cut, lower, width):
    model = make_runtime(cut, lower, width, dense=cut < 0).backbone
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    optimizer = DeadWireAdamW(model, ANCHOR, .35, reinit=True, lr=.003, weight_decay=.4)
    try:
        assert all(torch.count_nonzero(wire.compact) == 0 for wire in optimizer.wires)
        for _ in range(2):
            update(model, optimizer)
        assert optimizer.integrity()["locked_max_abs_drift"] == 0.0
        targeted = {wire.name for wire in optimizer.wires}
        assert any(torch.count_nonzero(wire.compact) > 0 for wire in optimizer.wires)
        assert all(int(name.split(".")[1]) >= (cut if cut >= 0 else 3) for name in targeted)
        for name, param in model.named_parameters():
            if name not in targeted:
                assert torch.equal(param, before[name])
    finally:
        optimizer.close()
    native = NexusExpanseUnified(model, default_model().reader.counts)
    raw = native.snapshot(snapshot_quant="int8")
    restored = NexusExpanseUnified.restore(raw, fast_kv_cache=True)
    assert restored.snapshot(snapshot_quant="int8") == raw
    assert native._config() == restored._config()


def test_tie_order_is_per_physical_matrix_and_math_rows_are_capped():
    qkv = _lowest("layers.4.attn.in_proj_weight", torch.zeros(6, 2), .5)
    assert qkv.reshape(3, 4).tolist() == [[True, True, False, False]] * 3
    monarch = _lowest("layers.4.ffn.fc1.b1", torch.zeros(2, 2, 2), .5)
    assert monarch.reshape(2, 4).tolist() == [[True, True, False, False]] * 2
    data = dict(math=b"m" * 96, prose=b"p" * 128, code=b"c" * 128)
    geometry = SimpleNamespace(seed=42, batch_per_domain=2, context=16)
    rows = dead_wire_rows(data, geometry, 0, focus_domain="all")
    admitted = [raw[index * 16:index * 16 + 17] for raw, index in rows]
    math = sum(len(raw) for raw in admitted if raw.startswith(b"m"))
    assert 0 < math * 100 <= 15 * sum(map(len, admitted))


def test_cli_resume_keeps_mask_identity_and_export_int8(tmp_path):
    initial, anchor, train, check, snapshot = (tmp_path / name for name in ("init.pt", "anchor", "train", "check", "out.pt"))
    initial.write_bytes(make_runtime(4, 24).snapshot(snapshot_quant="int8"))
    anchor.write_bytes(ANCHOR)
    train.write_bytes(TRAIN * 10)
    check.write_bytes(b"ring: label verification" * 10)
    run = tmp_path / "run"
    command = [sys.executable, "-m", "nexus_expanse.cli", "train", "--device", "cpu",
               "--directory", str(run), "--init-snapshot", str(initial), "--dead-wire-fraction", ".35",
               "--dead-wire-anchor-bin", str(anchor), "--dead-wire-reinit", "--train-file", str(train),
               "--eval-file", str(check), "--epochs", "2", "--epoch-limit", "1", "--steps-per-epoch", "1",
               "--eval-blocks", "1", "--batch-per-domain", "1", "--ema-decay", ".5", "--save-snapshot", str(snapshot)]
    subprocess.check_output(command)
    assert not snapshot.exists()
    # A changed anchor cannot resume a frozen mask/checkpoint.
    anchor.write_bytes(b"Fallen spruce on a hill.")
    rejected = subprocess.run(command, capture_output=True, text=True)
    assert rejected.returncode == 2 and "identity" in rejected.stderr
    anchor.write_bytes(ANCHOR)
    rows = [json.loads(line) for line in subprocess.check_output(command, text=True).splitlines()
            if line.startswith("{")]
    result = rows[-1]
    assert result["snapshot_quant"] == "int8" and result["exact_state"] and result["donor_forward_calls"] == 0
    receipt = json.loads((run / "gate17.json").read_text())
    proofs = [epoch["telemetry"]["dead_wire"] for epoch in receipt["epochs"]]
    assert proofs[0] == proofs[1] == receipt["dead_wire"]
    assert result["dead_wire"]["locked_max_abs_drift"] == 0.0 and result["dead_wire"]["int8_repack_exact"]
