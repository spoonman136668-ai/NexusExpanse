"""Standalone adapter controls plus opt-in real Phase 78b synthetic integration."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import native_nexus_backend as n


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def format_fixture(messages):
    return ("\n".join(m["role"] + ": " + m["content"] for m in messages) + "\nassistant: ").encode()


@dataclass(frozen=True)
class Edit:
    prompt: bytes
    target: bytes


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, 2)
        self.requires_grad_(False).eval()


class Boundary:
    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.index = -1

    def append(self, byte):
        self.index += 1
        scores = torch.full((256,), -torch.inf)
        scores[b"\xc3\xa9!ENDtail"[self.index % 10]] = 0
        return scores


def tiny_bytes(value=0):
    f = io.BytesIO()
    torch.save({"snapshot_quant": "int8", "value": value}, f)
    return f.getvalue()


class Unified:
    SNAPSHOT_LIMIT = 1024 * 1024
    calls = []

    @classmethod
    def restore(cls, raw, **kw):
        cls.calls.append(kw)
        state = torch.load(io.BytesIO(raw), weights_only=True)
        backbone = Tiny()
        with torch.no_grad():
            backbone.emb.weight.fill_(state["value"])
        return SimpleNamespace(snapshot_quant=state["snapshot_quant"], backbone=backbone,
                               stream=(cache := Boundary(backbone)), reset_context=cache.reset,
                               max_seq_len=64)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    Unified.calls.clear()
    raw = tiny_bytes()
    path = tmp_path / "model.pt"
    path.write_bytes(raw)
    trace = SimpleNamespace(guards=[], edits=[], candidate=tiny_bytes(1), donor=False)

    def read(path, limit, expected):
        payload = path.read_bytes()
        if len(payload) > limit or sha(payload) != expected:
            raise ValueError("snapshot SHA-256 mismatch")
        return payload

    @contextmanager
    def guard():
        receipt = SimpleNamespace(donor_forward_calls=0)
        trace.guards.append(receipt)
        yield receipt
        if receipt.donor_forward_calls:
            raise RuntimeError("donor execution")

    def edit(previous, edits, anchor, **kw):
        trace.edits.append((previous, edits, anchor, kw))
        return {"protected": (trace.candidate, {"protected": True, "target_steps": 28,
            "edit_layers": list(kw["edit_layers"]), "donor_forward_calls": 0,
            "exact_state": True, "int8_repack_exact": True,
            "source_sha256": sha(previous), "anchor_sha256": sha(anchor),
            "snapshot_sha256": sha(trace.candidate)})}

    monkeypatch.setattr(n, "_native", lambda: (read, Unified, Boundary, guard, Edit, edit, lambda scores, temp, top_p, rng: n._select(scores, n.Sampling(temperature=temp), rng)))
    projection = tmp_path / "projection.bin"
    heldout = tmp_path / "fw128.bin"
    projection.write_bytes(b"p" * 40)
    heldout.write_bytes(b"h" * 40)

    def create(**kw):
        return n.NativeNexusBackend(path, sha(raw), prompt_formatter=format_fixture, device="cpu", **kw)

    def policy(score):
        return n.SurgeryPolicy(projection, sha(projection.read_bytes()), heldout,
            sha(heldout.read_bytes()), (4, 5), score, "synthetic-only")

    return SimpleNamespace(raw=raw, path=path, trace=trace, create=create, policy=policy)


def test_contract_and_restore_options(fake):
    b = fake.create()
    for method in ("model_info", "format_prompt", "validate_sampling", "generate_stream", "apply_surgery"):
        assert callable(getattr(b, method))
    info = b.model_info()
    assert info["snapshot_sha256"] == sha(fake.raw)
    assert info["parameters"] == 512 and info["decode_dtype"] == "fp32"
    assert b.format_prompt([{"role":"user", "content":"é"}]) == b"user: \xc3\xa9\nassistant: "
    assert Unified.calls[-1] == dict(fast_decode=True, decode_device="cpu", fast_kv_cache=True,
                                     fast_bf16_decode=False, dola_layer=-1, cache_dola=True)


def test_sha_mismatch_before_restore(fake):
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        n.NativeNexusBackend(fake.path, "0" * 64, prompt_formatter=format_fixture, device="cpu")
    assert not Unified.calls


@pytest.mark.parametrize("bad", [{"dola_layer": 9}, {"dola_layer": True}, {"temperature": float("nan")},
    {"temperature": -1}, {"temperature": True}, {"seed": -1}, {"seed": True}, {"stop": ""},
    {"stop": ["x", 1]}, {"unknown": 0}, {"temperature": float("inf")}, {"stop": ["x"] * 17}])
def test_sampling_rejects(fake, bad):
    with pytest.raises(ValueError):
        fake.create().validate_sampling(bad)


def test_raw_stream_stop_and_mode_switch(fake):
    b = fake.create()
    chunks = list(b.generate_stream(b"x", 10, {"stop": "END", "dola_layer": 10}))
    assert chunks == [b"\xc3", b"\xa9", b"!"]
    assert b"".join(chunks).decode() == "é!"
    assert Unified.calls[-1]["dola_layer"] == 10 and Unified.calls[-1]["cache_dola"] is True
    assert b"".join(b.generate_stream(b"x", 2, {})) == b"\xc3\xa9"
    assert Unified.calls[-1]["dola_layer"] == -1
    assert all(g.donor_forward_calls == 0 for g in fake.trace.guards)
    assert b.model_info()["snapshot_sha256"] == sha(fake.raw)


@pytest.mark.parametrize("limit", [0, -1, 4097, True])
def test_invalid_max_bytes(fake, limit):
    with pytest.raises(ValueError):
        list(fake.create().generate_stream(b"x", limit, {}))


def test_incomplete_stop_prefix_is_not_lost(fake):
    b = fake.create()
    assert b"".join(b.generate_stream(b"x", 4, {"stop":"END"})) == b"\xc3\xa9!E"


def test_multibyte_stop_and_overlap(fake):
    b = fake.create()
    assert not list(b.generate_stream(b"x", 10, {"stop":["é", "é!"]}))
    assert b"".join(b.generate_stream(b"x", 10, {"stop":["!END", "END"]})) == b"\xc3\xa9"


def test_seeded_sampling_and_rng_isolation(fake):
    b = fake.create()
    rng_before = torch.random.get_rng_state().clone()
    def draw(seed):
        rng = torch.Generator().manual_seed(seed)
        return [n._select(torch.zeros(256), n.Sampling(temperature=1, seed=seed), rng)
                for _ in range(32)]
    assert draw(10) == draw(10)
    assert draw(10) != draw(11)
    assert b"".join(b.generate_stream(b"x", 3, {"temperature": .7, "seed": 7})) == b"\xc3\xa9!"
    assert torch.equal(rng_before, torch.random.get_rng_state())


def test_close_releases_lock_and_preserves_weights(fake):
    b = fake.create()
    g = b.generate_stream(b"x", 10, {})
    next(g)
    g.close()
    assert b.model_info()["snapshot_sha256"] == sha(fake.raw)
    assert list(b.generate_stream(b"x", 1, {})) == [b"\xc3"]


def test_mutation_quarantines(fake, monkeypatch):
    b = fake.create()
    original = Boundary.append
    def mutate(self, byte):
        with torch.no_grad():
            self.model.emb.weight.add_(1)
        return original(self, byte)
    monkeypatch.setattr(Boundary, "append", mutate)
    with pytest.raises(RuntimeError, match="integrity violation"):
        list(b.generate_stream(b"x", 2, {}))
    with pytest.raises(RuntimeError, match="quarantined"):
        b.model_info()


def test_donor_attempt_quarantines(fake, monkeypatch):
    b = fake.create()
    original = Boundary.append
    def donor(self, byte):
        fake.trace.guards[-1].donor_forward_calls += 1
        return original(self, byte)
    monkeypatch.setattr(Boundary, "append", donor)
    with pytest.raises(RuntimeError, match="donor"):
        list(b.generate_stream(b"x", 2, {}))
    with pytest.raises(RuntimeError, match="quarantined"):
        b.model_info()


def test_surgery_default_disabled(fake):
    with pytest.raises(PermissionError):
        fake.create().apply_surgery([])


@pytest.mark.parametrize("delta,accepted", [(0.009, True), (0.01, True), (0.0101, False), (-0.02, True)])
def test_stage_anchor_guard(fake, delta, accepted):
    from decimal import Decimal
    before = 5.0
    after = float(Decimal("5") + Decimal(str(delta)))
    b = fake.create(enable_surgery_endpoint=True, surgery_policy=fake.policy(
        lambda raw, heldout: before if raw == fake.raw else after))
    result = b.apply_surgery([{"prompt":"Tag: ", "target":"A"}])
    assert result["committed"] is accepted
    assert result["fw128_drift"] == pytest.approx(delta)
    assert b.model_info()["snapshot_sha256"] == sha(fake.trace.candidate if accepted else fake.raw)
    assert fake.path.read_bytes() == fake.raw
    assert fake.trace.edits[-1][3] == {"edit_layers":(4,5), "null_reg":0.1, "device":"cpu", "target_steps":28, "compare_unconstrained":False}


def test_cumulative_drift_guard(fake):
    a, c = fake.trace.candidate, tiny_bytes(2)
    scores = {fake.raw:5.0, a:5.008, c:5.016}
    b = fake.create(enable_surgery_endpoint=True, surgery_policy=fake.policy(lambda raw, _:scores[raw]))
    assert b.apply_surgery([{"prompt":"a", "target":"b"}])["committed"]
    fake.trace.candidate = c
    r = b.apply_surgery([{"prompt":"c", "target":"d"}])
    assert not r["committed"] and r["fw128_drift"] == .016 and r["incremental_drift"] == .008
    assert b.model_info()["snapshot_sha256"] == sha(a)


def test_default_mode_and_explicit_override(fake):
    b = fake.create(default_dola_layer=10)
    assert b.validate_sampling({}).dola_layer == 10
    assert b.validate_sampling({"dola_layer": -1}).dola_layer == -1


def test_bad_candidate_receipt_rolls_back(fake):
    b = fake.create(enable_surgery_endpoint=True, surgery_policy=fake.policy(lambda raw, _:5.0))
    original = b._edit
    def corrupt(*args, **kw):
        candidate, report = original(*args, **kw)["protected"]
        report["snapshot_sha256"] = "0" * 64
        return {"protected": (candidate, report)}
    b._edit = corrupt
    with pytest.raises(RuntimeError, match="custody"):
        b.apply_surgery([{"prompt":"a", "target":"b"}])
    assert b.model_info()["snapshot_sha256"] == sha(fake.raw)


def test_invalid_score_rolls_back(fake):
    b = fake.create(enable_surgery_endpoint=True, surgery_policy=fake.policy(lambda raw, _: float("nan")))
    with pytest.raises(RuntimeError, match="invalid fw128"):
        b.apply_surgery([{"prompt":"a", "target":"b"}])
    assert b.model_info()["snapshot_sha256"] == sha(fake.raw)


def test_stage_restore_failure_rolls_back(fake, monkeypatch):
    b = fake.create(enable_surgery_endpoint=True, surgery_policy=fake.policy(lambda raw, _:5.0))
    def fail(*args):
        raise RuntimeError("staged restore failure")
    monkeypatch.setattr(b, "_restore", fail)
    with pytest.raises(RuntimeError, match="staged restore failure"):
        b.apply_surgery([{"prompt":"a", "target":"b"}])
    assert b.model_info()["snapshot_sha256"] == sha(fake.raw)


@pytest.mark.skipif(os.environ.get("NEXUS_PHASE162B_NATIVE_TESTS") != "1", reason="requires clean pinned Phase 78b worktree")
def test_real_native_synthetic(tmp_path):
    # Real native test: opt in only when the verified source checkout is present.
    n._native()  # source pin validation, not a mock
    from nexus_expanse.cli import default_model
    from nexus_expanse.core import NexusExpanseByteCore
    from nexus_expanse.unified import NexusExpanseUnified
    from torch.nn import functional as F
    import math
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(75)
            model = NexusExpanseByteCore(dim=32, lower_dim=24, boundary_upper_start=4,
                n_layers=12, ffn_mult=2, n_heads=4, max_seq_len=32, dropout=0, ffn_kind="monarch")
        raw = NexusExpanseUnified(model, default_model().reader.counts).snapshot(snapshot_quant="int8")
        path = tmp_path / "tiny.pt"
        path.write_bytes(raw)
        proj, anchor = tmp_path / "project.bin", tmp_path / "fw128.bin"
        proj.write_bytes(b"At the lake. A wet stone. The shore.\n")
        anchor.write_bytes(b"Trees in the rain. Wind in grass.")
        def score(payload, heldout):
            # Synthetic native CE scorer, NOT the production fw128 protocol.
            model = NexusExpanseUnified.restore(payload).backbone
            text = torch.tensor([list(heldout[:32])])
            with torch.no_grad():
                return F.cross_entropy(model.forward_neural(text[:,:-1])[0].flatten(0,1), text[:,1:].flatten()).item()/math.log(2)
        # Force a rejection after real surgery to test exact rollback independent
        # of whether this random synthetic model happens to meet the threshold.
        real_scores = []
        def negative_control(payload, heldout):
            value = score(payload, heldout)
            real_scores.append(value)
            return 5.0 if payload == raw else 5.02
        policy = n.SurgeryPolicy(proj, sha(proj.read_bytes()), anchor, sha(anchor.read_bytes()),
            (4,5), negative_control, "synthetic-negative-control")
        b = n.NativeNexusBackend(path, sha(raw), prompt_formatter=format_fixture, device="cpu",
                                enable_surgery_endpoint=True, surgery_policy=policy)
        for mode in (-1, 10):
            out = b"".join(b.generate_stream(b"Tag: ", 3, {"dola_layer": mode}))
            assert len(out) == 3
        result = b.apply_surgery([{"prompt":"Tag: ","target":"A"}])
        assert not result["committed"] and len(real_scores) == 2
        assert path.read_bytes() == raw and b.model_info()["snapshot_sha256"] == sha(raw)
        # Run the actual native checkpoint through the actual HTTP wrapper too.
        import sys, json, threading
        from pathlib import Path
        from urllib.request import urlopen, Request
        sibling = Path(__file__).resolve().parent.parent / "phase162_nexus_local_server"
        sys.path.insert(0, str(sibling))
        try:
            import nexus_local_server as server
            with server.NexusHTTPServer(("127.0.0.1", 0), server.NativeHTTPBackend(b)) as http:
                worker = threading.Thread(target=http.serve_forever, kwargs={"poll_interval":.01}, daemon=True)
                worker.start()
                base = f"http://127.0.0.1:{http.server_port}"
                try:
                    with urlopen(base + "/health", timeout=10) as response:
                        info = json.load(response)
                        assert info["storage_dtype"] == "INT8" and info["compute_dtype"] == "FP32"
                        assert info["snapshot_sha256"] == sha(raw) and info["donor_forward_calls"] == 0
                    for stream in (False, True):
                        body = {"messages":[{"role":"user","content":"x"}], "temperature":0,
                                "dola_layer":10, "max_bytes":3, "stream":stream}
                        req = Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
                        with urlopen(req, timeout=15) as response:
                            payload = response.read().decode("utf-8", errors="strict")
                            assert response.status == 200
                            if stream:
                                assert payload.endswith("data: [DONE]\n\n") and '"error"' not in payload
                            else:
                                assert json.loads(payload)["usage"]["completion_tokens"] == 3
                finally:
                    http.shutdown()
                    worker.join(2)
                    assert not worker.is_alive()
        finally:
            sys.path.remove(str(sibling))
    finally:
        torch.set_num_threads(old)


def _http_module(monkeypatch):
    import sys
    from pathlib import Path
    sibling = Path(__file__).resolve().parent.parent / "phase162_nexus_local_server"
    monkeypatch.syspath_prepend(str(sibling))
    import nexus_local_server as server
    return server


def test_wired_http_native_end_to_end(fake, monkeypatch):
    import json
    from threading import Thread
    from urllib.request import urlopen, Request
    from urllib.error import HTTPError
    server = _http_module(monkeypatch)
    # The one-byte fixture prompt makes output deterministic, including a split UTF-8 code point.
    native = n.NativeNexusBackend(fake.path, sha(fake.raw), prompt_formatter=lambda _: b"x", device="cpu", default_dola_layer=10)
    def no_hash(*args):
        raise AssertionError("normal chat must not hash tensors")
    monkeypatch.setattr(native, "_weights", no_hash)
    backend = server.NativeHTTPBackend(native)
    with server.NexusHTTPServer(("127.0.0.1", 0), backend) as http:
        thread = Thread(target=http.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        def req(path, body=None):
            request = Request(f"http://127.0.0.1:{http.server_port}" + path,
                data=None if body is None else json.dumps(body).encode(), headers={"Content-Type":"application/json"})
            try:
                response = urlopen(request, timeout=4)
            except HTTPError as e:
                response = e
            with response:
                return response.status, response.read()
        try:
            status, raw = req("/health")
            health = json.loads(raw)
            assert status == 200 and health["storage_dtype"] == "INT8" and health["compute_dtype"] == "FP32"
            assert health["device"] == "cpu" and health["snapshot_sha256"] == sha(fake.raw) and health["donor_forward_calls"] == 0
            assert json.loads(req("/v1/models")[1])["data"][0]["id"] == "model"
            body = {"messages":[{"role":"user","content":"hello"}],"temperature":0,"max_bytes":9,"stop":"END"}
            status, raw = req("/v1/chat/completions", body)
            assert status == 200 and json.loads(raw)["choices"][0]["message"]["content"] == "é!"
            assert Unified.calls[-1]["dola_layer"] == 10 and Unified.calls[-1]["cache_dola"]
            status, raw = req("/v1/chat/completions", dict(body, stream=True, dola_layer=-1))
            assert status == 200 and raw.endswith(b"data: [DONE]\n\n")
            frames = [json.loads(x[6:]) for x in raw.split(b"\n\n") if x.startswith(b"data: {")]
            assert "".join(x["choices"][0]["delta"].get("content", "") for x in frames) == "é!"
            assert Unified.calls[-1]["dola_layer"] == -1
            assert req("/v1/surgery", {"edits":[]})[0] == 403
            assert req("/v1/chat/completions", dict(body, max_bytes=4097))[0] == 400
            assert req("/v1/chat/completions", dict(body, adaptive_minp=True))[0] == 400
            assert json.loads(req("/health")[1])["donor_forward_calls"] == 0
        finally:
            http.shutdown()
            thread.join(2)
            assert not thread.is_alive()


def test_wired_surgery_cumulative_rollback(fake, monkeypatch):
    server = _http_module(monkeypatch)
    a, c = fake.trace.candidate, tiny_bytes(2)
    scores = {fake.raw:5., a:5.008, c:5.016}
    native = fake.create(enable_surgery_endpoint=True, surgery_policy=fake.policy(lambda raw, _: scores[raw]))
    backend = server.NativeHTTPBackend(native)
    edits = [{"prompt":"a", "target":"b"}]
    with backend.apply_surgery(edits) as tx:
        assert tx.rejection is None
        tx.commit()
    fake.trace.candidate = c
    with backend.apply_surgery(edits) as tx:
        assert tx.rejection == "FW128_DRIFT_EXCEEDED"
    assert backend.model_info().snapshot_sha == sha(a)


def test_wired_cli_factory_requires_pinned_formatter(fake, monkeypatch, tmp_path):
    server = _http_module(monkeypatch)
    formatter = tmp_path / "formatter.py"
    formatter.write_text("def format_prompt(messages):\n    return b'x'\n")
    args = SimpleNamespace(checkpoint=str(fake.path), snapshot_sha256=sha(fake.raw),
        prompt_formatter=str(formatter), prompt_formatter_sha256="0"*64, device="cpu", dola_layer=10,
        enable_surgery_endpoint=False, surgery_policy=None, surgery_policy_sha256=None, audit_weights=False)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        server.create_native_backend(args)
    args.prompt_formatter_sha256 = sha(formatter.read_bytes())
    backend = server.create_native_backend(args)
    assert isinstance(backend, server.NexusBackend) and backend.format_prompt([{"role":"user","content":"hi"}]) == b"x"
    args.enable_surgery_endpoint = True
    with pytest.raises(ValueError, match="trusted file"):
        server.create_native_backend(args)


def test_explicit_hash_audit(fake, monkeypatch):
    native = fake.create(audit_weights=True)
    old = n._weight_digest
    calls = []
    def observe(model):
        calls.append(model)
        return old(model)
    monkeypatch.setattr(n, "_weight_digest", observe)
    assert list(native.generate_stream(b"x", 1, {})) == [b"\xc3"]
    assert len(calls) == 2
