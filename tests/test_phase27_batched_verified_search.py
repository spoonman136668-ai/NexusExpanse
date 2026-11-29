"""Offline regression and performance checks for shared-prefill byte search."""

from contextlib import nullcontext
from dataclasses import replace
import json
import statistics
import time

import pytest
import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from nexus_expanse import cli
from nexus_expanse.kv_cache import CandidateKVCache, CausalKVCache
from nexus_expanse.ssd_engram import SSDEngramStore
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch, make_verifier

PROMPT = b"Add the integers.\n41+1="


@pytest.fixture(autouse=True)
def cpu_settings():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


@pytest.fixture
def snapshot():
    return cli.default_model().snapshot(snapshot_quant="int8")


def byte_forecasts(raw):
    for byte in raw:
        distribution = torch.zeros(256, dtype=torch.float64)
        distribution[byte] = 1.0
        yield distribution


@pytest.mark.parametrize("preamble,stop,answer,allow_think", [
    (b"\n\n", b"\n\n", b"42\n\n", False),
    (b"\t\t", b"\t\t", b"42\t\t", False),
    (b"<think>check\n\n</think>\r\n\n", b"\n", b"42\n", True),
    (b"\n\n<think>check\n\n</think>\n\n", b"\n\n", b"42\n\n", True),
    (b"", b"\n\n", b"42\n\n", False),
])
def test_whitespace_stop_waits_for_answer_content(snapshot, monkeypatch, preamble, stop, answer, allow_think):
    expected = preamble + answer
    raw = expected + b"extra"
    monkeypatch.setattr(VerifiedByteSearch, "_forecasts", lambda self, prompt: byte_forecasts(raw))
    engine = VerifiedByteSearch(snapshot)
    verify = make_verifier("arithmetic", PROMPT, allow_think=allow_think)
    result = engine.run(PROMPT, verify, candidates=1, max_bytes=len(raw), stop_bytes=stop, allow_think=allow_think)
    assert result.selected.raw == expected and result.selected.verification.passed
    assert result.donor_forward_calls == 0


def test_stop_guard_keeps_custom_delimiters_and_bounded_empty_output(snapshot, monkeypatch):
    verify = make_verifier("arithmetic", PROMPT)
    engine = VerifiedByteSearch(snapshot)
    raw = b"\n!42\n\n"
    monkeypatch.setattr(VerifiedByteSearch, "_forecasts", lambda self, prompt: byte_forecasts(raw))
    result = engine.run(PROMPT, verify, candidates=1, max_bytes=len(raw), stop_bytes=b"\n!")
    assert result.selected.raw == b"\n!" and not result.selected.verification.passed
    raw = b"\n\n\n\n"
    result = engine.run(PROMPT, verify, candidates=1, max_bytes=len(raw), stop_bytes=b"\n\n")
    assert result.selected.raw == raw and not result.selected.verification.passed


def test_scratchpad_stop_uses_only_the_four_specified_whitespace_bytes(snapshot, monkeypatch):
    expected = b"<think>check</think>\n\v\n"
    raw = expected + b"extra"
    monkeypatch.setattr(VerifiedByteSearch, "_forecasts", lambda self, prompt: byte_forecasts(raw))
    engine = VerifiedByteSearch(snapshot)
    verify = make_verifier("arithmetic", PROMPT, allow_think=True)
    result = engine.run(PROMPT, verify, candidates=1, max_bytes=len(raw), stop_bytes=b"\n", allow_think=True)
    assert result.selected.raw == expected


def proposals(result):
    return tuple(replace(row, seconds=0) for row in result.candidates)


@pytest.mark.parametrize("candidates", [1, 4, 8])
@pytest.mark.parametrize("use_engram", [False, True])
@pytest.mark.parametrize("allow_think", [False, True])
def test_shared_prefill_replays_and_keeps_exact_cpu_greedy(snapshot, tmp_path, capsys, monkeypatch,
                                                         candidates, use_engram, allow_think):
    max_bytes = 32
    stop = b"\n\n" if use_engram else b"\x00\xff"
    answer = (b"<think>sum</think>\n\n42\n\n" if allow_think else b"\n\n42\n\n")
    archive = tmp_path / "snapshot.pt"
    archive.write_bytes(snapshot)
    extra = ()
    store = nullcontext(None)
    if use_engram:
        data, index = tmp_path / "fit.bin", tmp_path / "index.db"
        data.write_bytes((PROMPT + answer + b"\x00") * 200)
        SSDEngramStore.build(data, index, max_order=8)
        store = SSDEngramStore(index)
        extra = ("--engram-index", str(index), "--engram-alpha", "0.9")
    cli.main(["generate", "--snapshot", str(archive), "--prompt-text", PROMPT.decode(),
              "--max-bytes", str(max_bytes), "--always-wake", "--no-episodic", *extra])
    greedy = bytes.fromhex(json.loads(capsys.readouterr().out)["generated_hex"])

    prefills, batches = [], []
    prefill, append = NexusExpanseUnified.prefill, CandidateKVCache.append

    def counted_prefill(model, raw, **kwargs):
        prefills.append(raw)
        return prefill(model, raw, **kwargs)

    def counted_append(cache, observed):
        batches.append(tuple(observed))
        return append(cache, observed)

    monkeypatch.setattr(NexusExpanseUnified, "prefill", counted_prefill)
    monkeypatch.setattr(CandidateKVCache, "append", counted_append)
    with store as engram:
        engine = VerifiedByteSearch(snapshot, always_wake=True, no_episodic=True, engram=engram, engram_alpha=0.9)
        verify = make_verifier("arithmetic", PROMPT, allow_think=allow_think)
        options = dict(candidates=candidates, seed=2701, max_bytes=max_bytes, stop_bytes=stop, allow_think=allow_think)
        first = engine.run(PROMPT, verify, **options)
        assert prefills == [PROMPT]
        assert bool(batches) is (candidates > 1)
        assert all(len(batch) == candidates-1 for batch in batches)
        second = engine.run(PROMPT, verify, **options)
        assert proposals(first) == proposals(second)
    candidate = first.candidates[0]
    assert candidate.raw == greedy[:len(candidate.raw)]
    if use_engram:
        assert candidate.raw == answer and candidate.verification.passed
    assert first.donor_forward_calls == second.donor_forward_calls == 0


@pytest.mark.parametrize("initial", [b"short prompt", b"full window: " + b"p"*48])
def test_batched_cache_prefix_is_bit_exact_and_lanes_are_isolated(snapshot, initial):
    model = NexusExpanseUnified.restore(snapshot, fast_decode=True)
    model.no_episodic = True
    model.reader.minimum_probability = 2.0
    model.prefill(initial, adapt=False)
    original = tuple(model.stream.history)
    a, b = (model.stream.fork_candidates(4) for _ in range(2))
    if len(original) < model.max_seq_len:
        bounded = model.stream.fork_candidates(4, max_appends=2)
        prefix_keys, _, tail_keys, _ = bounded.kv[0]
        assert prefix_keys.shape[1] == len(original)
        assert tail_keys.shape == (4, prefix_keys.shape[0], 2, prefix_keys.shape[2])
        for _ in range(2):
            bounded.append([0] * 4)
        with pytest.raises(ValueError, match="append budget"):
            bounded.append([0] * 4)
    left, right = [], []
    for step in range(40):
        left.append(a.append([step, step+1, 15, 250]))
        right.append(b.append([step if step < 5 else 17, 42, 15, 253]))
    for index in range(5):
        assert torch.equal(left[index][0], right[index][0])
    # Changes in other lanes may never affect the lane that observed identical history.
    assert all(torch.equal(one[2], two[2]) for one, two in zip(left, right, strict=True))
    assert tuple(model.stream.history) == original
    assert a.tokens.shape[1] == model.max_seq_len and not a.kv
    # Match a separately advanced scalar cache both before and after rollover.
    for step, rows in enumerate(left):
        torch.testing.assert_close(rows[0], model.stream.append(step), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("opts", [{"no_episodic": False}, {"no_episodic": True, "adapt": True}, {"always_wake": False}])
def test_ineligible_modes_keep_serial_restore(snapshot, monkeypatch, opts):
    engine = VerifiedByteSearch(snapshot, **({"always_wake": True, "no_episodic": True} | opts))

    def forbidden(*args):
        pytest.fail("ineligible search entered batch decode")

    monkeypatch.setattr(CausalKVCache, "fork_candidates", forbidden)
    prefills = []
    prefill = NexusExpanseUnified.prefill

    def counted(model, raw, *, adapt=False):
        prefills.append(adapt)
        return prefill(model, raw, adapt=adapt)

    monkeypatch.setattr(NexusExpanseUnified, "prefill", counted)
    result = engine.run(PROMPT, make_verifier("arithmetic", PROMPT), candidates=4, max_bytes=5)
    assert prefills == [opts.get("adapt", False)] * 4 and result.donor_forward_calls == 0


def test_batch_oom_retries_seeded_serial_search(snapshot, monkeypatch):
    prompt = b"41+1="
    verify = make_verifier("arithmetic", prompt)
    options = dict(candidates=4, max_bytes=4, seed=2711)
    engine = VerifiedByteSearch(snapshot, always_wake=True, no_episodic=True)
    serial = VerifiedByteSearch(snapshot, always_wake=True, no_episodic=True, batch_candidates=False)
    expected = serial.run(prompt, verify, **options)

    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("mock batch allocation")

    monkeypatch.setattr(CausalKVCache, "fork_candidates", out_of_memory)
    result = engine.run(prompt, verify, **options)
    assert proposals(result) == proposals(expected) and result.donor_forward_calls == 0


def test_cpu_shared_prefill_reduces_serial_k8_wall_time():
    geometry = scaling.Geometry(2702, 64, 128, 1, 1, 1, 1, 2, 4)
    model = scaling.model_for(geometry, "causal_attention_skill", torch.device("cpu"))
    snapshot = scaling.build_unified(model, {scaling.STREAM: b"Byte windows.\n"*16}).snapshot(snapshot_quant="int8")
    prompt = b"Context for a bounded byte forecast.\n" * 8 + PROMPT
    verify = make_verifier("arithmetic", prompt)
    options = dict(candidates=8, max_bytes=40, stop_bytes=b"\x00\xff", seed=2702)
    engines = [VerifiedByteSearch(snapshot, always_wake=True, no_episodic=True, batch_candidates=batch)
               for batch in (False, True)]
    timings = {engine.batch_candidates: [] for engine in engines}
    for index in range(4):
        result = {}
        for engine in (engines if index % 2 == 0 else engines[::-1]):
            started = time.perf_counter()
            report = engine.run(prompt, verify, **options)
            elapsed = time.perf_counter() - started
            if index:
                timings[engine.batch_candidates].append(elapsed)
            result[engine.batch_candidates] = report
            assert all(len(row.raw) == options["max_bytes"] for row in report.candidates)
            assert report.donor_forward_calls == 0
        assert result[False].candidates[0].raw == result[True].candidates[0].raw
    serial, batched = (statistics.median(timings[mode]) for mode in (False, True))
    print(f"K=8 CPU median wall seconds: serial={serial:.4f}, batched={batched:.4f}, speedup={serial/batched:.2f}x")
    assert batched < serial
