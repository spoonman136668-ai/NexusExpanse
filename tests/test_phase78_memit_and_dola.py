import json

import pytest
import torch

from nexus_expanse.cli import main
from nexus_expanse.dola import DoLa
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch
from nexus_expanse.weight_surgery import Edit, edit_snapshots
from tests.test_phase75_nullspace_surgery import snapshot


@pytest.mark.parametrize(("cut", "lower", "width"), [(-1, 0, 32), (4, 0, 32), (4, 768, 1024)])
def test_spread_edit_is_native_exact_and_touches_only_selected_layers(cut, lower, width):
    raw = snapshot(cut, lower, dim=width)
    edited, report = edit_snapshots(raw, [Edit(b"Key: ", b"xy"), Edit(b"Name: ", b"z")],
                                    b"A stream meets another stream.", edit_layers=(4, 5),
                                    target_steps=2, device="cpu")["protected"]
    assert report["edit_layers"] == [4, 5] and report["exact_state"] and report["int8_repack_exact"]
    assert all(row["patch_l2"] > 0 for row in report["layers"])
    assert report["donor_forward_calls"] == 0 and report["target_l2"] == .005
    before, after = (NexusExpanseUnified.restore(item) for item in (raw, edited))
    a, b = (run.backbone.state_dict() for run in (before, after))
    assert {key for key in a if not torch.equal(a[key], b[key])} == {
        "layers.4.ffn.fc2.b2", "layers.5.ffn.fc2.b2",
    }
    assert before.snapshot(snapshot_quant="int8") == raw and after.snapshot(snapshot_quant="int8") == edited
    assert before._config() == after._config()
    if lower:
        slow = VerifiedByteSearch(edited, dola_layer=3)
        fast = VerifiedByteSearch(edited, dola_layer=3, fast_kv_cache=True)
        assert torch.equal(slow.forecast_trace(b"Key: ", b"xy"), fast.forecast_trace(b"Key: ", b"xy"))


def test_dola_mask_only_uses_the_deep_distribution():
    config = DoLa(0, .5, .1)
    deep = torch.tensor([0., -.2, -4.])
    shallow = torch.tensor([3., 0., -40.])
    out = config.contrast(deep, shallow)
    assert out.argmax().item() == 1 and out[2] == -torch.inf
    assert DoLa(0, 0., 1.).contrast(deep, shallow).softmax(0).tolist() == [1., 0., 0.]


@pytest.mark.parametrize("tap", [3, 4])
def test_dola_narrow_projection_and_exact_boundary_stream(tap):
    raw = snapshot(4, 24)
    opts = dict(dola_layer=tap, no_episodic=True)
    a = VerifiedByteSearch(raw, **opts)
    b = VerifiedByteSearch(raw, **opts, fast_kv_cache=True)
    prompt, continuation = b"Local:", bytes(range(40)) + b"end."
    regular = a.forecast_trace(prompt, continuation)
    assert torch.equal(regular, b.forecast_trace(prompt, continuation))
    assert torch.equal(regular[:7], a.forecast_trace(prompt, continuation[:6] + b"different")[:7])
    assert not torch.equal(regular, VerifiedByteSearch(raw, no_episodic=True).forecast_trace(prompt, continuation))
    runtime = NexusExpanseUnified.restore(raw, dola_layer=tap)
    plain = NexusExpanseUnified.restore(raw)
    for byte in prompt + continuation:
        runtime.step(byte, adapt=False)
        plain.step(byte, adapt=False)
    def kv_bytes(stream):
        return sum(tensor.nbytes for pair in stream.kv for tensor in pair)

    assert kv_bytes(runtime.stream) == kv_bytes(plain.stream)
    extra = 0 if tap == 3 else (24 + 256) * torch.tensor([], dtype=torch.float32).element_size()
    assert runtime.stream.tensor_bytes == plain.stream.tensor_bytes + extra
    payload = runtime.snapshot(snapshot_quant="int8")
    if tap == 3:
        resumed = NexusExpanseUnified.restore(payload, fast_kv_cache=True, dola_layer=tap)
        assert torch.equal(runtime.step(65, adapt=False).patch, resumed.step(65, adapt=False).patch)
    else:
        with pytest.raises(ValueError, match="pre-eviction"):
            NexusExpanseUnified.restore(payload, dola_layer=tap)


def test_edit_and_dola_cli_entrypoints(tmp_path, capsys):
    raw = snapshot(4, 24)
    source, edited, anchor, edits, pack = (tmp_path / name for name in ("source.pt", "edited.pt", "a", "e", "p"))
    source.write_bytes(raw)
    anchor.write_bytes(b"At the dock one can see plants.")
    edits.write_text('{"prompt":"Tag: ","target":"A"}\n')
    pack.write_text('{"id":"simple","suite":"gsm8k","prompt":"2+2=","answer":"4","max_bytes":2}\n')
    main(["edit-weights", "--snapshot", str(source), "--out-snapshot", str(edited), "--anchor-bin", str(anchor),
          "--edits-jsonl", str(edits), "--edit-layers", "4,5", "--device", "cpu", "--target-steps", "2"])
    assert json.loads(capsys.readouterr().out)["edit_layers"] == [4, 5]
    common = ["--snapshot", str(edited), "--dola-layer", "3", "--fast-kv-cache"]
    for command in (
        ["decode", "--prompt-text", "Tag: ", "--max-bytes", "2"],
        ["search-verified", "--prompt-text", "2+2=", "--candidates", "2", "--max-bytes", "2",
         "--verifier", "arithmetic", "--entropy-branching", "--branch-entropy-threshold", "0"],
        ["eval-ladder", "--tasks-jsonl", str(pack)],
    ):
        main(command + common)
        report = json.loads(capsys.readouterr().out)
        assert report["dola_layer"] == 3 and report["donor_forward_calls"] == 0
    assert source.read_bytes() == raw
