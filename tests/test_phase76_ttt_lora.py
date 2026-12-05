import json

import pytest
import torch

from nexus_expanse.cli import default_model, main
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.ttt_lora import PromptAdapter, TTTOptions, adapted_runtime, fit
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import VerifiedByteSearch, ungraded_candidate


def snapshot(cut, lower=0, width=32, context=16):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(760)
        model = NexusExpanseByteCore(dim=width, n_heads=4, n_layers=5, ffn_mult=2,
                                    max_seq_len=context, dropout=0.0, boundary_upper_start=cut,
                                    lower_dim=lower, untied_readout=True)
    return NexusExpanseUnified(model, default_model().reader.counts).snapshot(snapshot_quant="int8")


@pytest.mark.parametrize(("cut", "lower", "width"), [(-1, 0, 32), (4, 0, 32), (4, 768, 1024)])
def test_prompt_local_adapter_replays_without_touching_base(cut, lower, width):
    raw = snapshot(cut, lower, width)
    model = NexusExpanseUnified.restore(raw)
    options = TTTOptions(steps=1)
    prompt = b"map: caf\xc3\xa9 = cobalt;"
    observed = b"abc\x00\xff"
    baseline = VerifiedByteSearch(raw, no_episodic=True)
    engine = VerifiedByteSearch(raw, no_episodic=True, ttt_steps=1)
    assert torch.equal(baseline.forecast_trace(prompt, observed),
                       VerifiedByteSearch(raw, no_episodic=True, ttt_steps=0).forecast_trace(prompt, observed))
    assert model.snapshot(snapshot_quant="int8") == raw
    before = NexusExpanseUnified.restore(raw).prefill(prompt).mixed
    with adapted_runtime(model, prompt, options):
        assert not torch.equal(before, model.prefill(prompt).mixed)
        assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
        assert all(layer.qkv_adapter is None for layer in model.backbone.layers[:max(0, cut)])
    assert model.snapshot(snapshot_quant="int8") == raw
    assert torch.equal(before, model.prefill(prompt).mixed)
    first = engine.forecast_trace(prompt, observed)
    assert torch.equal(first[:3], engine.forecast_trace(prompt, b"abX")[:3])
    assert torch.equal(first, engine.forecast_trace(prompt, observed))
    if cut == 4:
        fast = VerifiedByteSearch(raw, no_episodic=True, fast_kv_cache=True, ttt_steps=1)
        assert torch.equal(first, fast.forecast_trace(prompt, observed))


def test_fit_is_deterministic_and_cleanup_runs_on_error():
    raw = snapshot(4)
    runtime = NexusExpanseUnified.restore(raw)
    before = torch.random.get_rng_state()
    initial = PromptAdapter(runtime.backbone, 8)
    assert all(torch.count_nonzero(projection.b) == 0 for group in initial.projections for projection in group)
    assert fit(runtime.backbone, b"a", TTTOptions(steps=6)) is None
    with pytest.raises(RuntimeError, match="fixture interruption"):
        with adapted_runtime(runtime, b"local context", TTTOptions(steps=2)):
            runtime.prefill(b"local context")
            raise RuntimeError("fixture interruption")
    assert torch.equal(before, torch.random.get_rng_state())
    assert runtime.snapshot(snapshot_quant="int8") == raw


def test_entropy_search_fits_once_and_forks_the_adapted_prompt(monkeypatch):
    from nexus_expanse import verified_search

    real_fit = verified_search.fit
    calls = []

    def record(model, prompt, options):
        calls.append(prompt)
        return real_fit(model, prompt, options)

    monkeypatch.setattr(verified_search, "fit", record)
    raw = snapshot(4)
    prompt = b"key is violet; "
    engine = VerifiedByteSearch(raw, ttt_steps=2, fast_kv_cache=True, entropy_branching=True,
                                branch_entropy_threshold=0)
    out = engine.run(prompt, ungraded_candidate, candidates=3, max_bytes=4)
    assert calls == [prompt] and out.branching["kv_forks"] == 2
    control = VerifiedByteSearch(raw, ttt_steps=2, fast_kv_cache=True)
    assert out.candidates[0].raw == control.run(prompt, ungraded_candidate, candidates=1, max_bytes=4).selected.raw
    assert out.donor_forward_calls == 0


def test_three_cli_routes_exercise_opt_in(tmp_path, capsys):
    raw = snapshot(4)
    path = tmp_path / "snapshot.pt"
    path.write_bytes(raw)
    pack = tmp_path / "tasks.jsonl"
    pack.write_text('{"id":"sample","suite":"gsm8k","prompt":"key = 2; key =","answer":"2","max_bytes":3}\n')
    options = ["--ttt-steps", "1", "--ttt-rank", "8", "--fast-kv-cache", "--snapshot", str(path)]
    for command in (
        ["decode", "--prompt-text", "key = 2;", "--max-bytes", "2"],
        ["search-verified", "--prompt-text", "2+2=", "--verifier", "arithmetic",
         "--candidates", "1", "--max-bytes", "2"],
        ["eval-ladder", "--tasks-jsonl", str(pack)],
    ):
        main([*command, *options])
        report = json.loads(capsys.readouterr().out)
        assert report["ttt_steps"] == 1 and report["ttt_rank"] == 8
        assert report["donor_forward_calls"] == 0 and path.read_bytes() == raw


def test_monitored_ladder_engine_retains_prompt_adaptation():
    from types import SimpleNamespace

    from nexus_expanse.cli import _agent_engine

    raw = snapshot(4)
    common = dict(self_monitor=True, always_wake=False, no_episodic=True)
    enabled = _agent_engine(raw, "cpu", SimpleNamespace(**common, ttt_steps=1))
    disabled = _agent_engine(raw, "cpu", SimpleNamespace(**common))
    assert enabled.monitor_factory is not None
    assert enabled.ttt == TTTOptions(steps=1) and disabled.ttt == TTTOptions()
