"""Offline rotary attention, snapshot, and CLI compatibility tests."""

from dataclasses import replace
import json
import math
from types import SimpleNamespace

import pytest
import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.phase28_rope_long_context import CONTEXT, LENGTHS, SEEDS, fixture
from nexus_expanse import cli
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.jepa import state_hash
from nexus_expanse.ssd_engram import SSDEngramStore
from nexus_expanse.unified import NexusExpanseUnified


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


def model(**overrides):
    return NexusExpanseByteCore(**(dict(dim=32, n_heads=4, n_layers=2, ffn_mult=2, max_seq_len=16,
                                       dropout=0.0, pos_encoding="rope", rope_scale=4.0) | overrides))


def test_learned_default_keeps_weights_forecasts_and_snapshot_format():
    options = dict(dim=32, n_heads=4, n_layers=2, ffn_mult=2, max_seq_len=16, dropout=0.0)
    torch.manual_seed(2801)
    default = NexusExpanseByteCore(**options).eval()
    torch.manual_seed(2801)
    explicit = model(pos_encoding="learned", rope_scale=1.0).eval()
    assert state_hash(default) == state_hash(explicit)
    rows = torch.arange(16)[None]
    assert torch.equal(default.forward_neural(rows)[0], explicit.forward_neural(rows)[0])
    data = {scaling.STREAM: b"Training bytes for local serialization.\n"}
    a, b = (scaling.build_unified(core, data) for core in (default, explicit))
    assert a.snapshot() == b.snapshot()
    _, config = a._config()
    assert "pos_encoding" not in config and "rope_base" not in config and "rope_scale" not in config


def test_ntk_phase_table_values_and_16k_bound_without_position_parameters():
    core = model(max_seq_len=4096, rope_base=12000.0, rope_scale=4.0)
    assert core.pos_emb is None and core.decode_context == 16_384
    assert all("rotary" not in name and "pos_emb" not in name for name in core.state_dict())
    bounded = core.eval().new_kv_cache()
    assert bounded.limit == 16_384 and bounded.tensor_bytes == 0
    with pytest.raises(ValueError, match="rotary context bounds"):
        core.forward_neural(torch.zeros((1, bounded.limit + 1), dtype=torch.long))
    cosine, sine = core.rotary.phases(16383, 16384)
    base = 12000.0 * 4.0 ** (8 / 6)
    theta = 16383 * torch.pow(base, -torch.arange(0, 8, 2).float() / 8)
    assert torch.equal(cosine[0], theta.cos())
    assert torch.equal(sine[0], theta.sin())
    narrow = model(n_heads=16)
    assert narrow.rotary.sin[9, 0].item() == torch.tensor(9 / 4).sin().item()


@pytest.mark.parametrize("overrides,match", [
    (dict(dim=24, n_heads=8), "even attention head"),
    (dict(rope_base=float("inf")), "base must be positive"),
    (dict(rope_scale=0.5), "scale must be at least 1"),
    (dict(rope_scale=1e300), "outside FP32"),
    (dict(n_heads=3), "invalid rotary attention geometry"),
])
def test_rejects_invalid_rope_contracts(overrides, match):
    with pytest.raises(ValueError, match=match):
        model(**overrides)


@pytest.mark.parametrize("sdpa", [False, True])
def test_train_fp32_phase_rotation_and_bf16_backward(sdpa):
    torch.manual_seed(2802)
    core = model(use_sdpa=sdpa, ffn_kind="dense").train()
    core.grad_checkpoint = True
    raw = torch.randint(256, (2, 16))
    expected = model(use_sdpa=not sdpa, ffn_kind="dense").train()
    expected.load_state_dict(core.state_dict())
    torch.testing.assert_close(core.forward_neural(raw)[0], expected.forward_neural(raw)[0],
                               atol=1e-5, rtol=1e-5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = core.forward_neural(raw)[0].float().square().mean()
    loss.backward()
    grad = core.layers[0].attn.in_proj_weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize("sdpa", [False, True])
@pytest.mark.parametrize("kind", ["monarch", "dense"])
@torch.inference_mode()
def test_streaming_matches_independent_full_forward_at_1x_2x_4x_and_rollover(sdpa, kind):
    torch.manual_seed(2803)
    core = model(use_sdpa=sdpa, ffn_kind=kind).eval()
    prompt = torch.randint(256, (1, 13)).expand(4, -1)
    raw = torch.cat((prompt, torch.randint(256, (4, 52))), dim=1)
    full, hidden = core.forward_neural(raw[:, :64])[:2]
    for cut in (16, 32):
        logits, prefix = core.forward_neural(raw[:, :cut])[:2]
        assert torch.equal(logits, full[:, :cut]) and torch.equal(prefix, hidden[:, :cut])
    last = core.forward_neural(raw[:, 1:])[0][:, -1]
    cache = core.new_kv_cache()
    for index, byte in enumerate(raw[0, :64].tolist()):
        assert torch.equal(cache.append(byte), full[0, index])
    assert torch.equal(cache.append(int(raw[0, -1])), last[0])
    assert torch.equal(cache.rebuild(prompt[0].tolist()), full[0, 12])
    batch = cache.fork_candidates(4, max_appends=52)
    for index in range(13, 64):
        assert torch.equal(batch.append(raw[:, index].tolist()), full[:, index])
    assert torch.equal(batch.append(raw[:, -1].tolist()), last)
    assert tuple(cache.history) == tuple(prompt[0].tolist())


def unified(*, sdpa=True):
    core = model(use_sdpa=sdpa, ffn_kind="dense").eval()
    return scaling.build_unified(core, {scaling.STREAM: b"Small offline raw-byte fixture.\n" * 8})


@pytest.mark.parametrize("quant", ["fp32", "fp16", "int8"])
def test_snapshot_cursor_beyond_training_context_roundtrips(quant):
    runtime = unified()
    runtime.reader.minimum_probability = 2.0
    runtime.prefill(bytes(range(44)))
    archive = runtime.snapshot(snapshot_quant=quant)
    restored = NexusExpanseUnified.restore(archive, fast_decode=True)
    assert (restored.max_seq_len, restored.decode_context, len(restored.reader.events)) == (16, 64, 44)
    assert restored._config()[1]["use_sdpa"] and restored._config()[1]["rope_scale"] == 4.0
    same = NexusExpanseUnified.restore(restored.snapshot(snapshot_quant=quant))
    for candidate in (restored, same):
        candidate.reader.minimum_probability = 2.0
    for byte in bytes(range(44, 70)):
        assert torch.equal(restored.step(byte, adapt=False).mixed, same.step(byte, adapt=False).mixed)
    _, checks = cli.snapshot_checks(NexusExpanseUnified.restore(archive))
    assert checks["exact_state"] and checks["round_trip_probabilities"] == 0.0
    assert not any(checks["parity"].values())


def test_rope_cli_generate_search_livebench_and_engram(tmp_path, capsys):
    archive = tmp_path / "unified.pt"
    archive.write_bytes(unified().snapshot(snapshot_quant="int8"))
    prompt = b"A long local question with padding.\n41+1="
    answer = b"<think>sum</think>\n\n42\n\n"
    data, index = tmp_path / "fit.bin", tmp_path / "index.db"
    data.write_bytes((prompt + answer + b"\x00") * 120)
    SSDEngramStore.build(data, index, max_order=8)
    common = ("--snapshot", str(archive), "--always-wake", "--no-episodic",
              "--engram-index", str(index), "--engram-alpha", "0.9", "--max-bytes", "32")

    def call(*args):
        cli.main(list(args))
        result = json.loads(capsys.readouterr().out)
        assert result["donor_forward_calls"] == 0
        return result

    verify = call("verify", "--snapshot", str(archive))
    assert not any(verify["parity"].values()) and verify["round_trip_probabilities"] == 0.0
    generated = call("generate", *common, "--prompt-text", prompt.decode())
    search_args = ("search-verified", *common, "--prompt-text", prompt.decode(), "--verifier", "arithmetic",
                   "--allow-think", "--candidates", "4", "--seed", "2828")
    search = call(*search_args)
    replay = call(*search_args)
    assert search["verified"] and bytes.fromhex(search["selected_hex"]) == answer[:-1]
    assert generated["generated_hex"].startswith(search["selected_hex"])
    assert search["selected_hex"] == replay["selected_hex"] and search["selected_logprob"] == replay["selected_logprob"]
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(dict(question_id="probe", category="math", verifier="arithmetic",
                                         turns=[prompt.decode()])) + "\n", encoding="utf-8")
    eval_result = call("eval-livebench", *common, "--tasks-jsonl", str(tasks),
                       "--allow-think", "--candidates", "4")
    assert eval_result["overall_score"] == 1.0


def test_training_geometry_inherits_snapshot_and_rejects_flag_drift():
    geometry = scaling.Geometry(1, 32, 16, 2, 2, 1, 1)
    args = SimpleNamespace(pos_encoding=None, rope_base=None, rope_scale=None)
    config = unified()._config()[1]
    got = scaling.position_geometry(geometry, args, config)
    assert got == replace(geometry, pos_encoding="rope", rope_scale=4.0)
    args.rope_scale = 2.0
    with pytest.raises(ValueError, match="contradicts"):
        scaling.position_geometry(geometry, args, config)


def test_scored_manifest_inputs_are_disjoint_and_counterfactual_changes_one_byte():
    for seed in SEEDS:
        fit, held = fixture(seed)
        assert len(fit) == 96 and all(len(row) == CONTEXT + 1 for row in fit)
        assert tuple(held) == LENGTHS
        for length, pairs in held.items():
            assert len(pairs) == 12
            for a, b in pairs:
                assert len(a) == len(b) == length + 1
                assert sum(x != y for x, y in zip(a, b, strict=True)) == 1
                assert a[-32:] == b[-32:]
