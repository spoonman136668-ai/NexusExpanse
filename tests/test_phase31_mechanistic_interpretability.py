"""Offline integration for concepts, native ablation replay and drift telemetry."""

import hashlib
import json
import math

import numpy as np
import pytest
import torch

from benchmarks.phase31_mechanistic_interpretability import model_for, unified
from nexus_expanse import cli
from nexus_expanse.byte_decode import engram_forecast
from nexus_expanse.concept_sae import collect_residuals
from nexus_expanse.decision_trace import trace_decision
from nexus_expanse.deltanet import DeltaNetMonarchByteCore
from nexus_expanse.hybrid_backbone import HybridDeltaAttentionCore
from nexus_expanse.patching import CompactBigram
from nexus_expanse.ssd_engram import SSDEngramStore
from nexus_expanse.unified import NexusExpanseUnified


@pytest.fixture(autouse=True)
def cpu_settings():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


def invoke(capsys, *args):
    cli.main(list(map(str, args)))
    return json.loads(capsys.readouterr().out)


def test_concept_cli_artifact_is_bit_exact_bound_and_reports_causal_spans(tmp_path, capsys):
    snapshot, different, corpus, a, b = (tmp_path / name for name in ("snapshot.pt", "different.pt",
                                           "corpus.bin", "one.sae.pt", "two.sae.pt"))
    snapshot.write_bytes(unified(model_for(4200)).snapshot(snapshot_quant="int8"))
    different.write_bytes(unified(model_for(4199)).snapshot(snapshot_quant="int8"))
    raw = b"north:\xff\x1b[31m\x00 south:\nvertical" * 6
    corpus.write_bytes(raw)
    command = ("fit-sae", "--snapshot", snapshot, "--corpus", corpus, "--layer", 0,
               "--window", 16, "--features", 8, "--top-k", 3, "--steps", 18, "--seed", 4200)
    fit = invoke(capsys, *command, "--out", a)
    invoke(capsys, *command, "--out", b)
    assert a.read_bytes() == b.read_bytes()
    assert fit["snapshot_sha256"] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert fit["artifact_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()
    inspect = ("inspect-concepts", "--sae", a, "--corpus", corpus, "--span-bytes", 9, "--top-spans", 5)
    report = invoke(capsys, *inspect, "--snapshot", snapshot, "--sae-sha256", fit["artifact_sha256"])
    assert report["min_active"] == report["max_active"] == 3
    assert report["layer"] == 0 and report["rows"] == len(raw)
    assert sum(f["active_rows"] for f in report["features"]) == 3 * len(raw)
    assert report["dead_latents"] == sum(f["active_rows"] == 0 for f in report["features"])
    for feature in report["features"]:
        assert feature["sparsity"] == 1 - feature["active_rows"] / len(raw)
        assert [s["activation"] for s in feature["spans"]] == sorted(
            (s["activation"] for s in feature["spans"]), reverse=True)
        for span in feature["spans"]:
            start, end = span["start"], span["end"]
            assert 0 < end - start <= 9 and start // 16 == (end - 1) // 16
            assert bytes.fromhex(span["hex"]) == raw[start:end]
            assert all(char.isprintable() for char in span["preview"])
    trace = invoke(capsys, "trace-decision", "--snapshot", snapshot, "--sae", a, "--prompt-hex", "ff004041")
    assert trace["ablation"]["space"] == "sae_feature"
    assert trace["ablation"]["top"]["layer"] == 0
    assert trace["ablation"]["top"]["index"] != trace["ablation"]["control"]["index"]
    with pytest.raises(SystemExit) as exc:
        cli.main(list(map(str, (*inspect, "--snapshot", different))))
    assert exc.value.code == 2 and "parent snapshot SHA-256 mismatch" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["attention", "delta", "hybrid"])
def test_instrumented_backbones_preserve_native_prediction_and_causal_residuals(kind):
    torch.manual_seed(4131)
    if kind == "attention":
        model = model_for(4131)
    elif kind == "delta":
        model = DeltaNetMonarchByteCore(dim=16, n_heads=2, n_layers=2)
    else:
        model = HybridDeltaAttentionCore(dim=16, n_heads=2, max_seq_len=16)
    runtime = unified(model)
    runtime.prefill(b"saved cursor!")
    raw = runtime.snapshot(snapshot_quant="int8")
    prompt = b"raw\x00\xff prefix that rolls the short hybrid window"
    native = NexusExpanseUnified.restore(raw, fast_decode=True)
    native.reader.minimum_probability = 2.0
    expected = native.prefill(prompt, adapt=False).mixed
    trace = trace_decision(raw, prompt, always_wake=True)
    target = int(expected.argmax())
    assert trace["target_byte"] == target and trace["target_probability"] == float(expected[target])
    assert trace["neural_active"] and abs(trace["neural_dla_error"]) < 1e-5
    assert trace["donor_forward_calls"] == 0
    assert {d["component"] for d in trace["neural_dla"]} >= {"input", "mlp"}
    assert any(d["component"] == "attention_head" for d in trace["neural_dla"]) == (kind != "delta")
    assert any(d["component"] == "delta_recurrent" for d in trace["neural_dla"]) == (kind != "attention")
    assert trace["ablation"]["top"]["neural_logit_delta"] is not None
    layers = range(len(model.layers))
    a = collect_residuals(native, b"12345", layers, 12)
    b = collect_residuals(native, b"12345foo", layers, 12)
    assert all(torch.equal(a[i], b[i][:5]) for i in layers)


def test_episodic_and_engram_marginals_and_exact_ablation(tmp_path, capsys):
    prompt = b"red marker"
    native = unified(model_for(4100))
    for _ in range(32):
        native.episodic.observe_transition(prompt[-native.episodic.max_order:], 75)
    snapshot, db, source = (tmp_path / name for name in ("model.pt", "e.db", "source.bin"))
    snapshot.write_bytes(native.snapshot())
    source.write_bytes((prompt + b"K\n") * 40)
    SSDEngramStore.build(source, db, min_order=4, max_order=8)
    report = invoke(capsys, "trace-decision", "--snapshot", snapshot, "--prompt", prompt.decode(),
                    "--engram-index", db)
    loaded = NexusExpanseUnified.restore(snapshot.read_bytes(), fast_decode=True)
    forecast = loaded.prefill(prompt, adapt=False)
    with SSDEngramStore(db) as store:
        p, gain = engram_forecast(forecast.mixed, prompt, store, 0.35)
        no_memory = engram_forecast(forecast.patch, prompt, store, 0.35)[0]
        assert report["memory"]["ssd_engram"]["index_sha256"] == store.index_sha256
    target = int(p.argmax())
    assert report["target_byte"] == target and report["target_probability"] == float(p[target])
    ll = lambda row: math.log(float(row[target]))
    memory = report["memory"]
    assert gain > 0 and memory["ssd_engram"]["mixture_weight"] == gain
    assert memory["episodic"]["attribution_log_probability"] == ll(forecast.mixed) - ll(forecast.patch)
    assert memory["episodic"]["ablation_log_probability_delta"] == ll(no_memory) - ll(p)
    assert memory["ssd_engram"]["ablation_log_probability_delta"] == ll(forecast.mixed) - ll(p)


@pytest.mark.parametrize("kind", ["attention", "delta"])
def test_patch_sleep_then_wake_with_pending_byte(kind):
    counts = np.zeros((256, 256), dtype="<u4")
    counts[97, 97] = 60_000
    backbone = model_for(4198) if kind == "attention" else DeltaNetMonarchByteCore(dim=16, n_heads=2)
    raw = NexusExpanseUnified(backbone, CompactBigram.from_dense(counts)).snapshot()
    sleeping = trace_decision(raw, b"aa")
    assert not sleeping["neural_active"] and not sleeping["neural_dla"]
    assert sleeping["memory"]["episodic"]["enabled"]
    woke = trace_decision(raw, b"aab")
    native = NexusExpanseUnified.restore(raw, fast_decode=True)
    final = native.prefill(b"aab", adapt=False).mixed
    assert woke["neural_active"] and woke["target_probability"] == float(final[woke["target_byte"]])


def test_diff_cli_zero_identity_and_positive_weight_change(tmp_path, capsys):
    before, after, evaluation = (tmp_path / name for name in ("before.pt", "after.pt", "evaluation.bin"))
    parent = cli.default_model()
    before.write_bytes(parent.snapshot())
    with torch.no_grad():
        parent.backbone.layers[0].ffn.fc1.b1[0, 0, 0] += 0.5
    after.write_bytes(parent.snapshot())
    evaluation.write_bytes(bytes(range(64)))
    identical = invoke(capsys, "diff-snapshots", "--before", before, "--after", before, "--eval-file", evaluation)
    assert identical["groups"]["layers.0"]["linear_cka"] == 1.0
    assert identical["total_weight_frobenius"] == identical["peak_weight_singular_value"] == 0.0
    report = invoke(capsys, "diff-snapshots", "--before", before, "--after", after, "--eval-file", evaluation)
    changed = report["groups"]["layers.0"]
    assert changed["frobenius"] == pytest.approx(0.5)
    assert changed["effective_monarch"]["layers.0.ffn.fc1"]["top_singular_value"] > 0.0
    assert 0.0 < changed["linear_cka"] <= 1.0 and math.isfinite(changed["effective_rank_shift"])
    assert report["eval_sha256"] == hashlib.sha256(evaluation.read_bytes()).hexdigest()
    assert report["donor_forward_calls"] == 0


def test_diagnostics_accept_verified_standalone_int8_skill(tmp_path, capsys):
    from nexus_expanse.checkpoint_transport import CorrectedLinear, ImportedSkill
    from nexus_expanse.weight_editing import restore_skill, skill_snapshot

    torch.manual_seed(4231)
    model = ImportedSkill().eval()
    model.core.fixed_eval_geometry = True
    profile = torch.zeros(256, 256)
    profile[:, 0x4B] = 6.0
    model.static_byte_prior = profile.log_softmax(dim=-1)
    model.prior_alpha = 0.3
    layer = model.core.layers[0]
    base = layer.ffn.fc1
    layer.ffn.fc1 = CorrectedLinear(base, None, "spectral4")
    with torch.no_grad():
        layer.ffn.fc1.left.normal_(std=0.05)
        layer.ffn.fc1.right.normal_(std=0.05)
    before, after, corpus, artifact = (tmp_path / name for name in ("skill.pt", "changed.pt", "corpus.bin", "skill.sae.pt"))
    original = skill_snapshot(model, snapshot_quant="int8")
    before.write_bytes(original)
    receipt = invoke(capsys, "verify", "--snapshot", before)
    assert receipt["status"] == "PASS" and receipt["snapshot_kind"] == "standalone_skill"
    corpus.write_bytes(bytes(range(64)) + b"next-window")
    fit = invoke(capsys, "fit-sae", "--snapshot", before, "--corpus", corpus, "--out", artifact,
                 "--snapshot-sha256", receipt["snapshot_sha256"], "--features", 8, "--top-k", 3, "--steps", 16)
    inspect = invoke(capsys, "inspect-concepts", "--snapshot", before, "--corpus", corpus,
                     "--sae", artifact, "--sae-sha256", fit["artifact_sha256"])
    assert inspect["min_active"] == inspect["max_active"] == 3
    prompt = b"finite history" * 6
    trace = invoke(capsys, "trace-decision", "--snapshot", before, "--prompt-hex", prompt.hex(), "--sae", artifact)
    native = restore_skill(original)
    tokens = torch.tensor([list(prompt[-native.core.max_seq_len:])])
    expected = native(tokens)[0, -1].double().softmax(0)
    assert trace["target_byte"] == int(expected.argmax())
    assert trace["target_probability"] == float(expected[trace["target_byte"]])
    assert trace["memory"]["static_byte_prior"]["mixture_weight"] == 0.3
    assert not trace["memory"]["episodic"]["enabled"]
    assert abs(trace["neural_dla_error"]) < 1e-5
    assert trace["ablation"]["top"]["neural_logit_delta"] != 0.0
    with torch.no_grad():
        native.core.layers[0].ffn.fc1.left[0, 0] += 0.75
    after.write_bytes(skill_snapshot(native, snapshot_quant="int8"))
    diff = invoke(capsys, "diff-snapshots", "--before", before, "--after", after, "--eval-file", corpus)
    corrected = diff["groups"]["layers.0"]["effective_corrected"]["core.layers.0.ffn.fc1"]
    assert diff["total_weight_frobenius"] > 0.0 and corrected["top_singular_value"] > 0.0
    assert math.isfinite(diff["groups"]["layers.0"]["linear_cka"])
    assert all(report["donor_forward_calls"] == 0 for report in (receipt, fit, inspect, trace, diff))
