import json

import pytest
import torch

from benchmarks.phase64_five_pillar_eval_gate import MANIFEST, fixture_cases
from nexus_expanse.cli import default_model, main
from nexus_expanse.five_pillar_eval import DOMAINS, check_promotion_gate, corpus_checks, probe_specs
from nexus_expanse.specialist_bank import pack_bank


def test_all_rejection_codes_and_clean_approvals():
    baseline, cases = fixture_cases(64)
    for name, candidate, manifest, reasons in cases:
        report = check_promotion_gate(candidate, baseline, corpus_manifest=manifest)
        assert report["promotion_allowed"] == (not reasons), name
        assert report["blocking_reasons"] == reasons, name


def test_receipt_mismatch_missing_evidence_and_bad_manifest_fail_closed():
    baseline, cases = fixture_cases(64)
    candidate = cases[0][1]
    report = check_promotion_gate(candidate, dict(baseline, schema="other"), corpus_manifest=MANIFEST)
    assert report["blocking_reasons"] == ["BASELINE_PROTOCOL_MISMATCH"]
    report = check_promotion_gate(candidate, baseline)
    assert report["blocking_reasons"] == ["TRAIN_CORPUS_UNVERIFIED"]
    incomplete = dict(candidate, fw128_bpb=None)
    report = check_promotion_gate(incomplete, baseline, corpus_manifest=MANIFEST)
    assert report["blocking_reasons"] == ["FW128_ANCHOR_UNVERIFIED"]
    assert corpus_checks({"math_share": .1, "shared_32_byte_windows": {"code": True}})[1] == [
        "TRAIN_CORPUS_UNVERIFIED"]
    assert corpus_checks({"math_share": .1, "train_eval_32byte_overlap": {"prose": [0, 2]}})[1] == [
        "CORPUS_OVERLAP_DETECTED"]
    with pytest.raises(ValueError):
        check_promotion_gate(candidate, baseline, corpus_manifest=MANIFEST, max_fw128_drift=.011)


def test_offline_verifiers_and_bounded_code_controls():
    probes = {row[1]: row[3] for row in probe_specs(64)}
    assert probes["factual"](b"copper").passed
    assert not probes["reading"](b"maps").passed
    assert probes["bounded_python"](b"    return s[::-1]").passed
    assert not probes["bounded_python"](b"    return s").passed
    assert not probes["schema"](b'{"label":"blue","label":"green"}').passed


def test_eval_pillars_cli_snapshot_bank_fast_kv_and_baseline(tmp_path, capsys):
    torch.set_num_threads(1)
    snapshot = tmp_path / "model.pt"
    snapshot.write_bytes(default_model().snapshot(snapshot_quant="int8"))
    baseline, manifest = tmp_path / "baseline.json", tmp_path / "manifest.json"
    manifest.write_text(json.dumps(MANIFEST), encoding="utf-8")
    code = tmp_path / "code.bin"
    code.write_bytes(b"const ready = true;\nfn square(x: i32) -> i32 { x*x }\n")
    anchor = tmp_path / "fw.bin"
    anchor.write_bytes(b"A field record in plain text.\n")
    options = ["--code-eval", str(code), "--fw128-eval", str(anchor), "--candidates", "1", "--seed", "64"]

    def invoke(source, *args):
        main(["eval-pillars", *source, *options, *args])
        return capsys.readouterr().out

    source = ["--snapshot", str(snapshot)]
    first = invoke(source)
    assert invoke(source, "--fast-kv-cache") == first
    receipt = json.loads(first)
    assert list(receipt["pillars"]) == [*DOMAINS, "safety"]
    assert receipt["pillars"]["safety"]["provenance_accuracy"] == 1
    assert receipt["pillars"]["safety"]["citation_cascade_accuracy"] == 1
    assert receipt["pillars"]["safety"]["firewall_block_rate"] == 1
    assert receipt["donor_forward_calls"] == 0 and not receipt["promotion_allowed"]
    baseline.write_text(first, encoding="utf-8")
    compare = ["--compare-baseline", "--baseline-receipt", str(baseline), "--corpus-manifest", str(manifest)]
    decision = json.loads(invoke(source, *compare))
    assert decision["promotion_allowed"] and decision["blocking_reasons"] == []

    manifest_path = tmp_path / "bank.json"
    pack_bank(manifest_path, [f"code={snapshot}"], default="code")
    bank = json.loads(invoke(["--specialist-bank", str(manifest_path), "--route-mode", "explicit"],
                            *compare, "--fast-kv-cache"))
    assert bank["promotion_allowed"] and bank["routing"]
    assert bank["pillars"] == receipt["pillars"]


def test_antigravity_nested_corpus_manifest_math_share():
    manifest = {"train": {"domains": {"math": {"share_pct": 14.79}}},
                "shared_32_byte_windows": {"train_vs_eval": 0}}
    summary, reasons = corpus_checks(manifest)
    assert summary["math_share"] == 0.1479
    assert reasons == []
    math_domain = manifest["train"]["domains"]["math"]
    math_domain["share_pct"] = 15.01
    assert corpus_checks(manifest)[1] == ["TRAIN_MIX_MATH_CAP_EXCEEDED"]
    math_domain["share_pct"] = 15
    assert corpus_checks(manifest)[1] == []
    math_domain["share_pct"] = 100.01
    assert corpus_checks(manifest)[1] == ["TRAIN_CORPUS_UNVERIFIED"]
    math_domain.clear()
    math_domain["share"] = 0.12
    assert corpus_checks(manifest)[0]["math_share"] == 0.12
    manifest["math_share"] = 0.2
    assert corpus_checks(manifest)[1] == ["TRAIN_MIX_MATH_CAP_EXCEEDED"]
    manifest["math_share"] = None
    assert corpus_checks(manifest)[1] == ["TRAIN_CORPUS_UNVERIFIED"]


@torch.inference_mode()
def test_chunked_scores_shifted_bytes_across_real_batch_and_window_edges(monkeypatch):
    import math
    from torch.nn.functional import cross_entropy
    from nexus_expanse import perplexity
    from nexus_expanse.donor_assimilation import forbid_donor_forward

    model = default_model().backbone
    context = model.max_seq_len
    row = perplexity.ByteRatings("id", "prose", bytes(range(35)), bytes(range(35, 151)))
    raw = row.prompt + row.continuation
    windows = []
    score = perplexity._window_logits

    def record(backbone, inputs):
        windows.append(inputs.tolist())
        return score(backbone, inputs)

    monkeypatch.setattr(perplexity, "CHUNKED_TOKEN_BUDGET", 2 * context)
    monkeypatch.setattr(perplexity, "_window_logits", record)
    expected = 0.0
    for start in range(0, len(raw) - 1, context):
        source = raw[start:start + context]
        target = raw[start + 1:start + context + 1]
        first = max(0, len(row.prompt) - start - 1)
        if first >= len(target):
            continue
        logits = model.forward_neural(torch.tensor([list(source)]))[0][0]
        loss = cross_entropy(logits[first:len(target)].float(), torch.tensor(list(target[first:])),
                             reduction="none")
        expected += loss.sum(dtype=torch.float64).item() / math.log(2)
    with forbid_donor_forward() as guard:
        first = perplexity.chunked_log_loss(model, row, context=context)
        assert [len(batch) for batch in windows] == [2, 2]
        assert windows[0][0] == list(raw[context:2 * context])
        assert first == perplexity.chunked_log_loss(model, row, context=context)
        assert guard.donor_forward_calls == 0
    assert first == pytest.approx(expected, rel=1e-7, abs=1e-5)
    assert math.isfinite(perplexity.chunked_log_loss(model.to(torch.bfloat16), row, context=context))


def test_chunked_eval_pillars_replays_and_rejects_mixed_baseline_protocol(tmp_path, capsys):
    snapshot = tmp_path / "model.pt"
    snapshot.write_bytes(default_model().snapshot(snapshot_quant="int8"))
    data = tmp_path / "eval.bin"
    data.write_bytes(bytes(range(251)) * 2)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "train": {"domains": {"math": {"share_pct": 14.79}}}, "shared_32_byte_windows": {"train_vs_eval": 0},
    }), encoding="utf-8")
    base = ["eval-pillars", "--snapshot", str(snapshot), "--candidates", "1",
            "--prose-eval", str(data), "--fw128-eval", str(data), "--corpus-manifest", str(manifest)]

    def run(*args):
        main([*base, *args])
        return capsys.readouterr().out

    chunked = run("--bpb-mode", "chunked")
    assert run("--bpb-mode", "chunked", "--bpb-dtype", "fp32") == chunked
    report = json.loads(chunked)
    assert report["donor_forward_calls"] == 0
    assert report["pillars"]["prose"]["bytes"] == len(data.read_bytes()) - 32
    assert report["fw128_bpb"] == report["pillars"]["prose"]["bpb"]
    assert report["comparison_key"]["bpb_protocol"]["dtype"] == "fp32"

    # A valid frozen reference-format receipt must not be used for a chunked decision.
    baseline = tmp_path / "baseline.json"
    del report["comparison_key"]["bpb_protocol"]
    baseline.write_text(json.dumps(report), encoding="utf-8")
    assert json.loads(run("--bpb-mode", "chunked", "--baseline-receipt", str(baseline)))["blocking_reasons"] == [
        "BASELINE_PROTOCOL_MISMATCH"]
    baseline.write_text(chunked, encoding="utf-8")
    assert json.loads(run("--bpb-mode", "chunked", "--baseline-receipt", str(baseline)))["promotion_allowed"]
