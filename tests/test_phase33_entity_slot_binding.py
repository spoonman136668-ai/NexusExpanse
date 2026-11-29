"""Offline slot transition, archive and native decode integration."""

from io import BytesIO
import json
import math
from types import SimpleNamespace

import pytest
import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.phase33_entity_slot_binding import cache_probe, model_for, relationship_records, unified
from nexus_expanse import cli
from nexus_expanse.kv_cache import ExactSlotCandidateCache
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


@pytest.fixture
def slotted():
    core = model_for(4401, 8, context=32)
    with torch.no_grad():
        core.entity_binding.readout.weight.normal_(std=0.1, generator=torch.Generator().manual_seed(4401))
    return unified(core)


def invoke(capsys, *args):
    cli.main(list(map(str, args)))
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("quant", ["fp32", "fp16", "int8"])
def test_slot_cursor_survives_exactly_across_archive_modes(quant, slotted, tmp_path, capsys):
    slotted.prefill(bytes(range(44)), adapt=False)
    source_state = slotted.stream.slot_state
    output = tmp_path / "slots.pt"
    output.write_bytes(slotted.snapshot(snapshot_quant=quant))
    restored = NexusExpanseUnified.restore(output.read_bytes(), fast_decode=True)
    assert all(torch.equal(a, b) for a, b in zip(source_state, restored.stream.slot_state, strict=True))
    assert restored.snapshot(snapshot_quant=quant) == output.read_bytes()
    fresh = NexusExpanseUnified.restore(output.read_bytes())
    assert all(torch.equal(a, b) for a, b in zip(source_state, fresh.stream.slot_state, strict=True))
    for byte in b"rollover":
        assert torch.equal(restored.step(byte, adapt=False).mixed, fresh.step(byte, adapt=False).mixed)
    verify = invoke(capsys, "verify", "--snapshot", output)
    assert verify["snapshot_quant"] == quant and verify["exact_state"] and not any(verify["parity"].values())


def test_rollover_cache_and_fork_agree_exactly_with_independent_full_forward(slotted):
    archive = slotted.snapshot(snapshot_quant="int8")
    assert cache_probe(archive, 4401) == dict(prefill_max_diff=0.0, scalar_max_diff=0.0, batch_max_diff=0.0)
    model = NexusExpanseUnified.restore(archive, fast_decode=True)
    prompt = bytes(range(25))
    model.prefill(prompt)
    state = model.stream.slot_state
    branches = model.stream.fork_candidates(2)
    assert isinstance(branches, ExactSlotCandidateCache)
    branches.append((10, 11))
    assert all(torch.equal(a, b) for a, b in zip(state, model.stream.slot_state, strict=True))
    assert not torch.equal(branches.lanes[0].slot_state[0], branches.lanes[1].slot_state[0])


def test_inspection_reports_saved_cursor_relationships_spans_and_persistence(slotted, tmp_path, capsys):
    prompt = b"EA:u>B;EB:v>A;[gghhjjkk]SA<>B;[qqpp]EA=?"
    slotted.prefill(b"previous")
    snapshot = tmp_path / "slots.pt"
    snapshot.write_bytes(slotted.snapshot())
    report = invoke(capsys, "inspect-slots", "--snapshot", snapshot, "--prompt-hex", prompt.hex())
    assert report["entity_slots"] == 8 and report["starts_from_saved_cursor"]
    assert report["observed_bytes"] == len(prompt) and report["donor_forward_calls"] == 0
    assert report["active_slots"] == len(set(report["binding_winners"])) >= 2
    assert sum(slot["winning_bytes"] for slot in report["slots"]) == len(prompt)
    assert any(slot["persistence"] for slot in report["slots"])
    for group in report["slots"]:
        span = group["peak_span"]
        assert bytes.fromhex(span["hex"]) == prompt[span["start"]:span["end"]]
        assert all(item["intervening_bytes"] > 0 for item in group["persistence"])
    for index, row in enumerate(report["relationship_weights"]):
        assert row[index] == 0 and all(math.isfinite(weight) for weight in row)
        assert sum(row) == pytest.approx(1.0, abs=1e-6)


def test_enabled_generate_and_verified_evaluators_use_slots(slotted, tmp_path, monkeypatch, capsys):
    snapshot, task, ladder = (tmp_path / name for name in ("slots.pt", "task.jsonl", "ladder.jsonl"))
    snapshot.write_bytes(slotted.snapshot(snapshot_quant="int8"))
    task.write_text(json.dumps(dict(id="math", category="math", prompt="2+3=", verifier="arithmetic",
                                   max_bytes=5)) + "\n")
    ladder.write_text(json.dumps(dict(id="math", suite="gsm8k", prompt="What is 2+3?", answer="5",
                                     max_bytes=5, stop_text="\n")) + "\n")
    appends = []
    native = ExactSlotCandidateCache.append

    def counted(self, observed):
        appends.append(len(observed))
        return native(self, observed)

    monkeypatch.setattr(ExactSlotCandidateCache, "append", counted)
    shared = ("--snapshot", snapshot, "--always-wake", "--no-episodic")
    result = invoke(capsys, "generate", *shared, "--prompt-text", "2+3=", "--max-bytes", 5, "--self-monitor")
    assert result["generated_bytes"] == result["self_monitor"]["hidden_observations"] == 5
    result = invoke(capsys, "search-verified", *shared, "--prompt-text", "2+3=", "--max-bytes", 5,
                    "--candidates", 3, "--verifier", "arithmetic", "--self-monitor")
    assert result["candidates_tried"] == 3 and len(result["candidate_monitors"]) == 3
    assert appends and all(width == 2 for width in appends)
    live = invoke(capsys, "eval-livebench", *shared, "--tasks-jsonl", task, "--candidates", 3)
    report = invoke(capsys, "eval-ladder", *shared, "--tasks-jsonl", ladder, "--candidates", 3)
    assert live["counts"]["math"]["total"] == 1 and report["overall"]["total"] == 1
    assert live["donor_forward_calls"] == report["donor_forward_calls"] == 0


def test_zero_slots_omit_all_payload_keys_and_warm_start_can_enable(slotted):
    without = unified(model_for(4401, 0, context=32))
    source = without.snapshot()
    payload = torch.load(BytesIO(source), weights_only=True)
    assert "entity_slots" not in payload["config"] and "entity_slot_state" not in payload
    assert not any(name.startswith("entity_binding.") for name in payload["backbone"])
    args = SimpleNamespace(dim=None, context=None, layers=None, n_heads=None, skill_backbone=False, use_sdpa=False,
                           entity_slots=8)
    dim, depth, context, _, architecture = scaling.snapshot_geometry(without, args)
    geometry = scaling.Geometry(4401, dim, context, 1, 1, 1, 1, layers=depth, entity_slots=8)
    model = scaling.model_for(geometry, "causal_attention_skill", torch.device("cpu"), snapshot_architecture=architecture)
    scaling.initialize_from_snapshot(model, without)
    assert model.entity_binding.count == 8
    assert all(torch.equal(parameter, model.state_dict()[name]) for name, parameter in without.backbone.state_dict().items())
    args.entity_slots = None
    assert scaling.snapshot_geometry(slotted, args)[4]["config"]["entity_slots"] == 8
    args.entity_slots = 4
    with pytest.raises(ValueError, match="count must match"):
        scaling.snapshot_geometry(slotted, args)


def test_fixture_answers_both_follow_the_swapped_entity_not_the_query_identity():
    for prompt, answer in relationship_records(1234, 64):
        declared, _, swap, _, question = prompt.decode().split()
        pairs = {row[1]: row[3] + row[5] for row in declared.split(";") if row}
        moving, other, asked = swap[1], swap[4], question[1]
        assert asked in (moving, other)
        source = other if asked == moving else moving
        assert answer == pairs[source].encode()
        assert answer[0:1] != pairs[asked][0].encode()
