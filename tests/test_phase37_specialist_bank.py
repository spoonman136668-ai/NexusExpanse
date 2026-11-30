"""CLI and custody regressions for the causal specialist bank."""

import hashlib
import json
import weakref

import pytest

from benchmarks.phase34_bounded_agentic_runtime import write_jsonl
from nexus_expanse import cli, specialist_bank
from nexus_expanse.verified_search import VerifiedByteSearch


@pytest.fixture
def packed(tmp_path, capsys):
    # Identical payloads make the default-member tie break observable.
    raw = cli.default_model().snapshot(snapshot_quant="int8")
    files = {name: tmp_path / f"{name}=native.pt" for name in ("code", "math")}
    for path in files.values():
        path.write_bytes(raw)
    manifest = tmp_path / "bank.json"
    assert cli.main(["pack-specialist-bank", "--out", str(manifest), "--default-specialist", "math",
                     "--specialist", f"code={files['code']}", "--specialist", f"math={files['math']}"]) is None
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["schema"] == specialist_bank.SCHEMA and receipt["donor_forward_calls"] == 0
    assert receipt["specialist_bank_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert {row["snapshot_sha256"] for row in receipt["specialists"].values()} == {hashlib.sha256(raw).hexdigest()}
    assert receipt["specialists"]["math"]["path"] == files["math"].name
    return manifest, files


def test_route_scores_one_model_at_a_time_and_breaks_ties(packed, monkeypatch):
    path, _ = packed
    bank = specialist_bank.load_bank(path)
    original, live = specialist_bank._restore, []

    def track(*args, **kwargs):
        assert all(ref() is None for ref in live)
        model = original(*args, **kwargs)
        live.append(weakref.ref(model))
        return model

    monkeypatch.setattr(specialist_bank, "_restore", track)
    route = bank.route(b"1+2=", always_wake=True, no_episodic=True)
    assert len(live) == 2 and all(ref() is None for ref in live)
    assert route.specialist.name == "math" and route.method == "prompt_bpb"
    assert route.prompt_bpb["math"] == route.prompt_bpb["code"]
    assert bank.route(b"x", mode="explicit", labels=("code",)).report()["prompt_bpb"] == {}
    assert bank.route(b"x", mode="explicit", labels=("missing",)).specialist.name == "math"

    original_search = VerifiedByteSearch._restore
    live.clear()

    def track_candidate(engine):
        assert all(ref() is None for ref in live)
        model = original_search(engine)
        live.append(weakref.ref(model))
        return model

    monkeypatch.setattr(VerifiedByteSearch, "_restore", track_candidate)
    router = specialist_bank.RoutedSearch(bank, "explicit", device="cpu", always_wake=False, no_episodic=True)
    with router.session(b"1+2=", ("code",)) as (engine, _routing):
        engine.run(b"1+2=", cli.make_verifier("arithmetic", b"1+2="), candidates=3, max_bytes=1)
    # Explicit selection verifies one archive before the three serial candidates.
    assert len(live) == 4 and all(ref() is None for ref in live)


def test_manifest_rejects_tampered_snapshot_and_neural_pin(packed):
    path, files = packed
    manifest = json.loads(path.read_bytes())
    manifest["specialists"]["code"]["neural_state_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="neural state SHA-256"):
        specialist_bank.load_bank(path).route(b"prefix", mode="explicit", labels=("code",))
    files["code"].write_bytes(files["code"].read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="snapshot SHA-256 mismatch"):
        specialist_bank.load_bank(path).route(b"prefix")


def test_generate_explicit_and_snapshot_source_exclusion(packed, capsys):
    path, files = packed
    args = ["--prompt-text", "def f():", "--max-bytes", "2", "--always-wake", "--no-episodic"]
    cli.main(["generate", "--specialist-bank", str(path), "--route-mode", "explicit", "--route-domain", "code", *args])
    routed = json.loads(capsys.readouterr().out)
    cli.main(["generate", "--snapshot", str(files["code"]), *args])
    direct = json.loads(capsys.readouterr().out)
    assert routed["routing"]["specialist"] == "code" and routed["routing"]["method"] == "explicit"
    assert routed["generated_hex"] == direct["generated_hex"] and routed["snapshot_sha256"] == direct["snapshot_sha256"]
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["generate", "--snapshot", str(files["code"]), "--specialist-bank", str(path), *args])


def test_ladder_and_livebench_route_with_ledger_pins(packed, tmp_path, capsys, monkeypatch):
    path, specs = packed
    bank = specialist_bank.load_bank(path)
    ladder, live, ledger = (tmp_path / name for name in ("ladder.jsonl", "live.jsonl", "receipt.jsonl"))
    write_jsonl(ladder, [
        dict(suite="livebench", category="math", id="number", turns=["1+2="], max_bytes=4),
        dict(suite="terminal_sandbox", id="terminal", prompt="What is the value?", tests=["assert 1 == 1"], max_steps=1),
    ])
    write_jsonl(live, [dict(question_id="number", category="math", turns=["1+2="], max_bytes=4)])
    def proposal(_engine, prompt, *_args, **_kwargs):
        action = b'{"tool":"finish","args":{"answer":"3"}}'
        return (b"3\n" if prompt == b"1+2=" else action), -1.0

    monkeypatch.setattr(VerifiedByteSearch, "_proposal", proposal)
    cmd = ["eval-ladder", "--specialist-bank", str(path), "--route-mode", "explicit", "--tasks-jsonl", str(ladder)]
    cli.main([*cmd, "--ledger-jsonl", str(ledger)])
    report = json.loads(capsys.readouterr().out)
    saved = json.loads(ledger.read_bytes())
    assert saved["routing"] == report["routing"] and saved["specialist_bank_sha256"] == bank.sha256
    first, second = saved["routing"]
    assert first["method"] == "explicit" and first["snapshot_sha256"] == bank.members["math"].snapshot_sha256
    assert second["method"] == "prompt_bpb" and second["specialist"] == "math"
    assert report["overall"]["passed"] == 2 and report["donor_forward_calls"] == 0
    raw = specs["math"].read_bytes()
    with pytest.raises(SystemExit):
        cli.main([*cmd, "--ledger-jsonl", str(specs["math"])])
    assert specs["math"].read_bytes() == raw
    capsys.readouterr()
    cli.main(["eval-livebench", "--specialist-bank", str(path), "--route-mode", "explicit", "--tasks-jsonl", str(live),
              "--candidates", "1", "--max-bytes", "4"])
    board = json.loads(capsys.readouterr().out)
    assert board["tasks"][0]["routing"]["specialist"] == "math" and board["math"] == 1


def test_ladder_explicit_matches_exact_names_before_domain_families(packed, tmp_path, capsys, monkeypatch):
    _, specs = packed
    pack = tmp_path / "families.jsonl"
    write_jsonl(pack, [
        dict(suite="gsm8k", id="gsm", prompt="1+2=", answer=3, max_bytes=4),
        dict(suite="math500", id="math500", prompt="1+2=", answer=3, max_bytes=4),
        dict(suite="humaneval", id="code", prompt="def f(x):\n    ",
             tests=[dict(args=[1], expected=3)], max_bytes=4),
        dict(suite="livebench", id="reasoning", category="reasoning", turns=["Name the answer."],
             ground_truth="3", max_bytes=4),
        dict(suite="livebench", id="arithmetic", category="math", turns=["1+2="], max_bytes=4),
        dict(suite="gpqa_diamond", id="gpqa", prompt="Choose A.", answer="A", max_bytes=4),
        dict(suite="hle_diamond_text", id="hle", prompt="Name the number.", answer="3", max_bytes=4),
        dict(suite="long_doc_qa", id="document", prompt="Name the entry.", answer="3",
             document="The entry is 3.", max_steps=1),
    ])

    def proposal(_engine, _prompt, length, *_args, **_kwargs):
        answer = b'{"tool":"finish","args":{"answer":"3"}}' if length > 4 else b"3\n"
        return answer, -1.0

    monkeypatch.setattr(VerifiedByteSearch, "_proposal", proposal)
    base = ("math", "coding", "general")
    expected = dict(gsm="math", math500="math", code="coding", reasoning="general",
                    arithmetic="math", gpqa="general", hle="general", document="general")
    for label, exact, selected in (
        ("families", (), expected),
        ("exact", ("gsm8k", "livebench", "long_doc_qa"),
         dict(expected, gsm="gsm8k", reasoning="livebench", document="long_doc_qa")),
    ):
        manifest = tmp_path / f"{label}.json"
        specialist_bank.pack_bank(manifest, [f"{name}={specs['math']}" for name in (*base, *exact)])
        cli.main(["eval-ladder", "--specialist-bank", str(manifest), "--route-mode", "explicit",
                  "--tasks-jsonl", str(pack)])
        report = json.loads(capsys.readouterr().out)
        assert {row["id"]: row["specialist"] for row in report["routing"]} == selected
        assert all(row["method"] == "explicit" and row["prompt_bpb"] == {} for row in report["routing"])
        assert report["donor_forward_calls"] == 0
