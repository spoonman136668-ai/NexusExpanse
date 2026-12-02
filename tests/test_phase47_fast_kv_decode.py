"""Opt-in attention decoding, retained windows, and CLI composition."""

import json
from itertools import count
from types import SimpleNamespace

import pytest
import torch

from nexus_expanse import cli
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.kv_cache import CandidateKVCache
from nexus_expanse.verified_search import VerifiedByteSearch, ungraded_candidate


@pytest.fixture(autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original)


def source(limit=80):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(417)
        model = NexusExpanseByteCore(dim=32, n_heads=4, max_seq_len=limit, n_layers=2,
                                   ffn_mult=2, dropout=0, enable_skip=True).eval()
    cache = model.new_kv_cache(batched=True)
    return cache


@pytest.mark.parametrize("lanes", [1, 8])
@pytest.mark.parametrize("prompt_length", [1, 29, 79, 80])
def test_fast_cache_logits_match_split_cache(lanes, prompt_length):
    cache = source()
    cache.rebuild(range(prompt_length))
    old = cache.fork_candidates(lanes)
    fast = CandidateKVCache(cache, lanes, 80 - prompt_length, fast_kv_cache=True)
    pointers = [pair[0].data_ptr() for pair in fast.kv]
    for step in range(10):
        observed = [(step + lane * 41) % 256 for lane in range(lanes)]
        torch.testing.assert_close(fast.append(observed), old.append(observed), atol=1e-4, rtol=0)
    assert [pair[0].data_ptr() for pair in fast.kv] == pointers
    assert all(pair[0].shape[:3] == (lanes, 4, 80) for pair in fast.kv)
    assert list(cache.history) == list(range(prompt_length))


@pytest.mark.parametrize("fast", [False, True])
@torch.inference_mode()
def test_stride_64_rebuilds_twice_and_matches_retained_window(fast):
    cache = source()
    cache.rebuild(range(cache.limit))
    old = cache.fork_candidates(2)
    stride = CandidateKVCache(cache, 2, 0, fast_kv_cache=fast, kv_evict_stride=64)
    expected = [list(cache.history), list(cache.history)]
    for step in range(128):
        observed = [step, step + 128]
        for events, byte in zip(expected, observed, strict=True):
            if len(events) == cache.limit:
                del events[:64]
            events.append(byte)
        logits = stride.append(observed)
        old.append(observed)
        assert stride.tokens.tolist() == expected
        reference = cache.model.forward_neural(torch.tensor(expected))[0][:, -1]
        torch.testing.assert_close(logits, reference, atol=1e-4, rtol=0)
    assert old.rebuild_count == 128 and stride.rebuild_count == 2


def test_bf16_attention_only_updates_active_cursor_and_is_prefix_exact():
    model = cli.default_model()
    payload = model.snapshot(snapshot_quant="int8")
    engine = VerifiedByteSearch(payload, always_wake=True, no_episodic=True, fast_kv_cache=True,
                                kv_evict_stride=8, fast_bf16_decode=True)
    restored = engine._restore()
    assert restored.backbone.emb.weight.dtype == torch.float32
    assert restored.stream.model.emb.weight.dtype == torch.bfloat16
    prompt = bytes(range(model.max_seq_len + 2))
    observed = bytes(range(25))
    a = engine.forecast_trace(prompt, observed)
    b = engine.forecast_trace(prompt, observed + b"changed suffix")
    assert a.dtype == torch.float64 and a.shape == (26, 256) and torch.isfinite(a).all()
    assert torch.equal(a, b[:len(a)])
    restored.prefill(prompt)
    for byte in observed:
        restored.step(byte, adapt=False)
        assert list(restored.reader.events) == list(restored.stream.history)
    result = engine.run(prompt, ungraded_candidate, candidates=8, max_bytes=8)
    assert result.donor_forward_calls == 0
    assert all(torch.isfinite(torch.tensor(candidate.logprob)) for candidate in result.candidates)


def test_explicit_default_flags_match_omitted_cli_defaults(tmp_path, capsys, monkeypatch):
    snapshot = tmp_path / "model.pt"
    snapshot.write_bytes(cli.default_model().snapshot(snapshot_quant="int8"))
    argv = ["search-verified", "--snapshot", str(snapshot), "--verifier", "arithmetic",
            "--prompt-text", "2+2=", "--max-bytes", "4", "--candidates", "2"]
    for options in ([], ["--kv-evict-stride", "1"]):
        clock = count()
        monkeypatch.setattr(cli, "time", SimpleNamespace(perf_counter=lambda: float(next(clock))))
        cli.main(argv + options)
        stdout = capsys.readouterr().out
        if not options:
            original = stdout
        else:
            assert stdout == original


def test_bf16_cli_composes_with_repair_monitor_and_staged_replay(tmp_path, capsys, monkeypatch):
    snapshot = tmp_path / "model.pt"
    snapshot.write_bytes(cli.default_model().snapshot(snapshot_quant="int8"))
    pack, log, policy = (tmp_path / name for name in ("tasks.jsonl", "replay.jsonl", "policy.json"))
    pack.write_text("".join(json.dumps(dict(suite="humaneval", id=str(i),
                                          prompt=f"# fixture {i}\ndef f(x):\n",
                                          tests=[dict(args=[1], expected=2)], max_bytes=8)) + "\n"
                            for i in range(5)))
    monkeypatch.setattr(cli.scaling, "git", lambda *args: b"a"*40 + b"\n" if args[0] == "rev-parse" else b"")
    switches = ["--snapshot", str(snapshot), "--fast-kv-cache", "--kv-evict-stride", "8",
                "--fast-bf16-decode", "--always-wake", "--no-episodic", "--candidates", "2"]
    math = ["search-verified", *switches, "--max-bytes", "8", "--verifier", "arithmetic",
            "--prompt-text", "2+2=", "--self-monitor"]
    for process in ("--process-verify", "--process-repair"):
        cli.main([*math, process])
        report = json.loads(capsys.readouterr().out)
        assert report["fast_bf16_decode"] and report["donor_forward_calls"] == 0
        assert "process_verification" in report
    cli.main(["eval-ladder", *switches, "--tasks-jsonl", str(pack), "--code-repair", "--replay-log", str(log)])
    report = json.loads(capsys.readouterr().out)
    assert report["donor_forward_calls"] == 0 and len(report["tasks"]) == 5
    assert all("code_repair" in task for task in report["tasks"])
    cli.main(["dream-replay", "--replay-log", str(log), "--out-policy", str(policy)])
    assert json.loads(capsys.readouterr().out)["config"]["K"] == 2
    cli.main(["harvest-verified", *switches, "--tasks-jsonl", str(pack), "--out-bin", str(tmp_path / "harvest.bin"),
              "--max-bytes", "8", "--code-repair", "--search-policy", str(policy)])
    report = json.loads(capsys.readouterr().out)
    assert report["fast_bf16_decode"] and report["donor_forward_calls"] == 0
