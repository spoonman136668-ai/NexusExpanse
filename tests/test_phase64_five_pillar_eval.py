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
