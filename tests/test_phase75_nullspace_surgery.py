import hashlib
import json
import subprocess
import sys

import pytest
import torch

from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.weight_surgery import Edit, edit_snapshots, parse_edits, solve_update


def snapshot(boundary, lower=0, *, ffn_kind="monarch", dim=32):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(75)
        model = NexusExpanseByteCore(dim=dim, lower_dim=lower, boundary_upper_start=boundary,
                                    n_layers=6, ffn_mult=2, n_heads=4, max_seq_len=32, dropout=0,
                                    ffn_kind=ffn_kind)
    return NexusExpanseUnified(model, default_model().reader.counts).snapshot(snapshot_quant="int8")


def test_closed_form_protects_anchor_directions():
    anchors = torch.tensor([[[9.0, 0.0], [-9.0, 0.0]]], dtype=torch.float64)
    covariance = anchors.transpose(-1, -2) @ anchors / 2
    keys = torch.tensor([[[1.0, 1.0]]], dtype=torch.float64)
    desired = torch.tensor([[[2.0]]], dtype=torch.float64)
    protected = solve_update(covariance, keys, desired, 0.1)
    free = solve_update(covariance, keys, desired, 0.1, protected=False)
    assert (anchors @ protected).abs().max() < (anchors @ free).abs().max() * 0.1
    torch.testing.assert_close(keys @ protected, desired, atol=0.01, rtol=0)


@pytest.mark.parametrize(("cut", "lower", "kind"), [
    (-1, 0, "dense"), (-1, 0, "monarch"), (4, 0, "monarch"), (4, 24, "monarch"),
])
def test_surgery_changes_only_native_down_projection(cut, lower, kind):
    raw = snapshot(cut, lower, ffn_kind=kind)
    result = edit_snapshots(raw, [Edit(b"Lamp code: ", b"A"), Edit(b"Set lamp -> ", b"12")],
                            b"At the lake. A wet stone. The shore.\n", compare_unconstrained=True)
    expected = "layers.4.ffn.fc2." if cut == -1 else "layers.5.ffn.fc2."
    expected += "weight" if kind == "dense" else "b2"
    before = NexusExpanseUnified.restore(raw)
    for edited, report in result.values():
        after = NexusExpanseUnified.restore(edited)
        assert report["exact_state"] and report["int8_repack_exact"]
        assert report["model_parameter_backprop"] is False and report["donor_forward_calls"] == 0
        assert report["edited_parameter"] == expected and report["patch_l2"] > 0
        assert before._config() == after._config()
        from_state, to_state = (model.backbone.state_dict() for model in (before, after))
        changed = {name for name in from_state if not torch.equal(from_state[name], to_state[name])}
        assert changed == {expected}
        assert after.snapshot(snapshot_quant="int8") == edited
        if cut != -1:
            fast = NexusExpanseUnified.restore(edited, fast_kv_cache=True)
            for byte in bytes(range(40)):
                assert torch.equal(after.step(byte, adapt=False).patch, fast.step(byte, adapt=False).patch)
    assert result["protected"][1]["projector_anchor_rms"] < result["unconstrained"][1]["projector_anchor_rms"]


def test_cli_snapshot_is_native_and_rejects_overwrite(tmp_path):
    initial = tmp_path / "source.pt"
    initial.write_bytes(snapshot(4, 24))
    edits, anchor, output = (tmp_path / name for name in ("edits.jsonl", "anchor.bin", "edited.pt"))
    edits.write_text(json.dumps(dict(prompt="Label lamp: ", target="é")) + "\n")
    anchor.write_bytes(b"Ant on a fern. Wood at the dock.\n")
    cli = [sys.executable, "-m", "nexus_expanse.cli"]
    cmd = [*cli, "edit-weights", "--snapshot", str(initial), "--edits-jsonl", str(edits),
           "--anchor-bin", str(anchor), "--out-snapshot", str(output)]
    report = json.loads(subprocess.check_output(cmd))
    verified = json.loads(subprocess.check_output([*cli, "verify", "--snapshot", str(output)]))
    assert verified["exact_state"] and report["edit_layer"] == 5
    assert report["snapshot_sha256"] == verified["snapshot_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert subprocess.run(cmd, capture_output=True).returncode == 2


def test_input_validation_rejects_duplicate_prompts_and_lower_edit_layer():
    with pytest.raises(ValueError, match="unique prompts"):
        parse_edits(b'{"prompt":"a","target":"b"}\n{"prompt":"a","target":"c"}')
    with pytest.raises(ValueError, match="upper layer"):
        edit_snapshots(snapshot(4, 24), [Edit(b"a", b"b")], b"anchor", edit_layer=3)
    with pytest.raises(ValueError, match="fit the snapshot"):
        edit_snapshots(snapshot(4, 24), [Edit(b"a" * 32, b"bc")], b"anchor")
