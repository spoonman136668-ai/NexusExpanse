"""Offline tests of native repair exports and opt-in decoding telemetry."""

from io import BytesIO
import json
import random

import pytest
import torch

from benchmarks.phase32_surgical_repair_self_monitor import PROMPT, planted_snapshot, trace_split
from nexus_expanse import cli
from nexus_expanse.checkpoint_transport import ImportedSkill
from nexus_expanse.concept_sae import pack_sae, sha256
from nexus_expanse.diagnostic_archive import restore_diagnostic_snapshot
from nexus_expanse.self_monitor import DecodeMonitor
from nexus_expanse.weight_editing import skill_snapshot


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


def invoke(capsys, *argv):
    cli.main(list(map(str, argv)))
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def planted(tmp_path):
    raw, sae = planted_snapshot(4301)
    snapshot, dictionary, heldout = [tmp_path / name for name in ("raw.pt", "feature.sae.pt", "unrelated.bin")]
    snapshot.write_bytes(raw)
    dictionary.write_bytes(sae)
    heldout.write_bytes(bytes(range(32, 125)))
    return snapshot, dictionary, heldout


@pytest.mark.parametrize("quant", ["fp32", "fp16", "int8"])
def test_repair_exports_qualified_native_archive_in_all_modes(quant, planted, tmp_path, capsys):
    snapshot, dictionary, heldout = planted
    output = tmp_path / "repaired.pt"
    report = invoke(capsys, "repair-feature", "--snapshot", snapshot, "--sae", dictionary,
                    "--feature-id", 0, "--scale", 0.0, "--prompt-hex", PROMPT.hex(), "--eval-file", heldout,
                    "--save-snapshot", output, "--snapshot-quant", quant)
    assert report["status"] == "PASS" and report["requested_update_rank"] == 1
    assert report["before"]["target_byte"] == report["after"]["target_byte"]
    assert report["feature_activation_delta"] < 0 and report["heldout_bpb_delta"] <= 0.05
    assert report["snapshot_sha256"] == sha256(output.read_bytes())
    dictionary.unlink()
    verify = invoke(capsys, "verify", "--snapshot", output, "--snapshot-sha256", report["snapshot_sha256"])
    assert verify["exact_state"] and verify["round_trip_probabilities"] == 0.0
    assert verify["snapshot_quant"] == quant and verify["donor_forward_calls"] == 0


def test_repair_noop_preserves_archive_with_nonempty_cursor(planted, tmp_path, capsys):
    snapshot, dictionary, heldout = planted
    model = restore_diagnostic_snapshot(snapshot.read_bytes())
    model.prefill(b"head context")
    raw = model.snapshot(snapshot_quant="int8")
    snapshot.write_bytes(raw)
    bound = torch.load(BytesIO(dictionary.read_bytes()), weights_only=True)
    bound["snapshot_sha256"] = sha256(raw)
    dictionary.write_bytes(pack_sae(bound))
    output = tmp_path / "same.pt"
    report = invoke(capsys, "repair-feature", "--snapshot", snapshot, "--sae", dictionary,
                    "--feature-id", 0, "--scale", 1, "--save-snapshot", output,
                    "--snapshot-quant", "int8", "--eval-file", heldout)
    assert output.read_bytes() == raw
    assert not report["cursor_reset"] and report["target_logit_delta"] == 0.0
    assert report["feature_activation_delta"] == 0.0 and report["heldout_bpb_delta"] == 0.0


def test_standalone_repair_preserves_other_parameters(planted, tmp_path, capsys):
    snapshot, dictionary, heldout = planted
    model = ImportedSkill().eval()
    model.core.fixed_eval_geometry = True
    raw = skill_snapshot(model)
    snapshot.write_bytes(raw)
    bound = torch.load(BytesIO(dictionary.read_bytes()), weights_only=True)
    bound["snapshot_sha256"] = sha256(raw)
    dictionary.write_bytes(pack_sae(bound))
    output = tmp_path / "standalone.pt"
    report = invoke(capsys, "repair-feature", "--snapshot", snapshot, "--sae", dictionary,
                    "--feature-id", 0, "--scale", 0.25, "--save-snapshot", output, "--eval-file", heldout)
    skill = restore_diagnostic_snapshot(output.read_bytes())
    original = restore_diagnostic_snapshot(raw)
    changed = {key for key, value in skill.state_dict().items() if not torch.equal(value, original.state_dict()[key])}
    assert changed == {"core.layers.0.attn.out_proj.weight"}
    unit = bound["decoder"][0].double()
    w, w2 = (instance.core.layers[0].attn.out_proj.weight.double() for instance in (original, skill))
    torch.testing.assert_close(unit @ w2, 0.25 * (unit @ w), atol=1e-7, rtol=1e-6)
    assert report["verification"]["exact_round_trip_state"] and not report["cursor_reset"]


def test_zero_training_joint_collapse_and_periodic_alerts_have_early_offsets():
    peak = torch.zeros(256, dtype=torch.float64)
    peak[17] = 1.0
    monitor = DecodeMonitor()
    for i in range(18):
        monitor.observe(i, peak, torch.ones(32))
    assert monitor.report()["alerts"][0]["kind"] == "joint_hidden_entropy_collapse"
    assert monitor.report()["alerts"][0]["byte_offset"] == 11
    monitor = DecodeMonitor()
    for byte in b"ab" * 4:
        monitor.observe(byte, torch.full((256,), 1 / 256), None)
    report = monitor.report()
    assert report["alerts"][0]["kind"] == "repeating_bytes"
    assert report["alerts"][0]["byte_offset"] == 7
    assert report["hidden_observations"] == 0 and report["latest"]["entropy_bits"] == 8.0


@pytest.mark.parametrize(("phrase", "period"), [(b" and 2.5 miles per hour", 23), (bytes(range(33, 97)), 64)])
def test_phrase_loops_flag_three_exact_repeats(phrase, period):
    assert len(phrase) == period
    flat = torch.full((256,), 1 / 256)
    monitor = DecodeMonitor()
    for byte in b"start:" + phrase * 2:
        monitor.observe(byte, flat, None)
    assert not monitor.report()["flagged"]
    for byte in phrase:
        monitor.observe(byte, flat, None)
    report = monitor.report()
    assert report["flagged"]
    assert report["latest"]["repeat_period"] == period
    assert report["alerts"][0]["kind"] == "repeating_bytes"
    assert report["alerts"][0]["repeat_period"] == period


def test_fit_monitor_deterministic_bound_and_opt_in_generation(planted, tmp_path, capsys):
    snapshot, _, _ = planted
    train, check, a, b = (tmp_path / name for name in ("train.jsonl", "check.jsonl", "a.monitor.pt", "b.monitor.pt"))
    rng = random.Random(4321)
    trace_split(train, rng, 10)
    trace_split(check, rng, 6)
    cmd = ("fit-monitor", "--snapshot", snapshot, "--traces-jsonl", train, "--eval-jsonl", check, "--steps", 40)
    first = invoke(capsys, *cmd, "--out", a)
    invoke(capsys, *cmd, "--out", b)
    assert a.read_bytes() == b.read_bytes()
    assert first["snapshot_sha256"] == sha256(snapshot.read_bytes())
    assert first["artifact_sha256"] == sha256(a.read_bytes())
    assert first["heldout"]["rows"] == 12
    base_cmd = ("generate", "--snapshot", snapshot, "--prompt-text", "hello raid", "--max-bytes", 16, "--always-wake")
    vanilla = invoke(capsys, *base_cmd)
    watched = invoke(capsys, *base_cmd, "--self-monitor", "--monitor", a, "--monitor-sha256", first["artifact_sha256"])
    assert vanilla["generated_hex"] == watched["generated_hex"] and "self_monitor" not in vanilla
    assert watched["self_monitor"]["hidden_observations"] == 16
    assert 0 <= watched["self_monitor"]["max_error_probability"] <= 1
    raw, _ = planted_snapshot(4302)
    snapshot.write_bytes(raw)
    with pytest.raises(SystemExit) as state:
        cli.main(list(map(str, (*base_cmd, "--self-monitor", "--monitor", a))))
    assert state.value.code == 2 and "parent snapshot SHA-256 mismatch" in capsys.readouterr().err


@pytest.mark.parametrize("candidates", [1, 4])
def test_search_flags_preserve_batched_and_serial_ranking(candidates, planted, capsys):
    snapshot, _, _ = planted
    cmd = ("search-verified", "--snapshot", snapshot, "--prompt-text", "4+6=", "--verifier", "arithmetic",
           "--always-wake", "--no-episodic", "--stop-text", "never stop", "--max-bytes", 15, "--candidates", candidates)
    base = invoke(capsys, *cmd)
    observed = invoke(capsys, *cmd, "--self-monitor")
    flags = observed.pop("candidate_monitors")
    assert len(flags) == candidates
    assert all(item["steps"] == item["hidden_observations"] == 15 for item in flags)
    assert observed.pop("self_monitor") in flags
    assert observed.pop("monitor_sha256") is None
    assert {k: v for k, v in base.items() if k != "wall_ms"} == {k: v for k, v in observed.items() if k != "wall_ms"}


def test_monitor_alert_prefix_has_no_future_dependence():
    from nexus_expanse.monitor_probe import _check_partitions

    with pytest.raises(ValueError, match="duplicate trace"):
        _check_partitions(4, [(b"before-aaaa", False), (b"bbbb", True)], [(b"later-aaaa", False), (b"cccc", True)])
    left, right = DecodeMonitor(), DecodeMonitor()
    flat = torch.full((256,), 1 / 256)
    for byte in b"aaabaaabb":
        left.observe(byte, flat, None)
        right.observe(byte, flat, None)
        assert left.report() == right.report()
    before = left.report()
    right.observe(99, flat, None)
    assert left.report() == before
