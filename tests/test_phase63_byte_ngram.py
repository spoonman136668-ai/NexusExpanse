import json
import subprocess
import sys

import pytest
import torch

from benchmarks.phase63_corpus import build
from benchmarks.prefix_causality_dev import run_ngram
from nexus_expanse.byte_ngram import ByteNgramHash, parse_orders
from nexus_expanse.cli import default_model, parser
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified


def test_hash_against_unsigned_integer_reference():
    model = ByteNgramHash(8, 331, "2,3,8", 4)
    tokens = bytes([255, 0, 128, 1, 6, 255, 7, 255, 128, 255])
    mask = (1 << 63) - 1
    with torch.no_grad():
        model.table.weight.copy_(torch.arange(331)[:, None].expand(-1, 4))
    observed = model.features(torch.tensor([list(tokens)]))[0, :, 0].tolist()
    expected = [0] * len(tokens)
    for pos in range(len(tokens)):
        for order in model.orders:
            if pos + 1 >= order:
                n = int.from_bytes(tokens[pos + 1 - order:pos + 1], "big")
                if n >> 63:
                    n ^= 0x17BDF4A727D3C92D
                n = (n ^ (order * 0x183C31C72051D687)) & mask
                n = ((n ^ (n >> 29)) * 0x4F1BBCDCBFA53E0B) & mask
                expected[pos] += (n ^ (n >> 32)) % model.table.num_embeddings
    assert observed == expected
    assert parse_orders("4,2") == (2, 4)
    for invalid in ("", "1,2", "2,2", "2,9"):
        with pytest.raises(ValueError):
            parse_orders(invalid)


def test_disabled_snapshot_defaults_and_gradient():
    torch.manual_seed(63)
    disabled = NexusExpanseByteCore(dim=32, ffn_mult=2, max_seq_len=8)
    torch.manual_seed(63)
    enabled = NexusExpanseByteCore(dim=32, ffn_mult=2, max_seq_len=8, ngram_hash_buckets=32)
    assert disabled.ngram is None
    assert torch.count_nonzero(enabled.ngram.gate) == 0
    assert all(torch.equal(enabled.state_dict()[name], t) for name, t in disabled.state_dict().items())
    options = parser().parse_args(["train", "--directory", "out", "--train-file", "train.bin"])
    assert (options.ngram_hash_buckets, options.ngram_orders, options.ngram_hash_dim) == (0, "2,3,4", 32)
    with torch.no_grad():
        enabled.ngram.gate.fill_(0.2)
    output = enabled.forward_neural(torch.arange(8)[None])[0]
    output.square().mean().backward()
    assert all(torch.count_nonzero(p.grad) > 0 for p in enabled.ngram.parameters())


@torch.inference_mode()
def test_int8_cached_full_prefix_eviction_and_live_cursor():
    with forbid_donor_forward() as guard:
        model = NexusExpanseByteCore(dim=32, n_layers=2, ffn_mult=2, max_seq_len=8, dropout=0.0,
                                    ngram_hash_buckets=63, ngram_orders="2,4,8", ngram_hash_dim=16)
        model.ngram.gate.fill_(0.4)
        runtime = NexusExpanseUnified(model, default_model().reader.counts)
        snapshot, checks = snapshot_checks(runtime, snapshot_quant="int8")
        assert checks["exact_state"] and checks["round_trip_probabilities"] == 0.0
        for stride in (1, 3):
            for fast in (False, True):
                restored = NexusExpanseUnified.restore(snapshot, fast_kv_cache=fast, kv_evict_stride=stride)
                history = []
                for byte in bytes(range(20)) + b"\x00\xff\x80":
                    if len(history) == model.max_seq_len:
                        del history[:stride]
                    history.append(byte)
                    assert torch.equal(restored.stream.append(byte),
                                       restored.forward_neural(torch.tensor([history]))[0][0, -1])
                    assert list(restored.stream.ngram_tail) == history[-7:]
        model = NexusExpanseUnified.restore(snapshot)
        model.prefill(b"initial context extending beyond eight bytes")
        live = model.snapshot(snapshot_quant="int8")
        resumed = NexusExpanseUnified.restore(live, fast_kv_cache=True)
        assert resumed.snapshot(snapshot_quant="int8") == live
        assert torch.equal(model.step(255, adapt=False).mixed, resumed.step(255, adapt=False).mixed)
        assert guard.donor_forward_calls == 0


def test_prefix_causality_100_probes():
    result = run_ngram()
    assert result["seeds"] == 100 and result["max_diff"] == 0.0 and not result["fails"]


def test_four_domains_are_disjoint_and_math_is_capped():
    fit, check, manifest = build()
    assert list(fit) == list(check)
    assert 100 * len(fit["math"]) == 15 * sum(map(len, fit.values()))
    assert manifest["shared_32_byte_windows"] == dict.fromkeys(fit, 0)


def test_train_cli_verify_int8_and_search_fast_kv(tmp_path):
    fit, check = tmp_path / "fit", tmp_path / "check"
    fit.write_bytes(b"abcdefghi" * 64)
    check.write_bytes(b"qrstuvwxyz" * 32)
    snapshot = tmp_path / "model.pt"
    subprocess.run([
        sys.executable, "-m", "nexus_expanse.cli", "train", "--device", "cpu",
        "--train-file", str(fit), "--eval-file", str(check), "--directory", str(tmp_path / "run"),
        "--dim", "32", "--context", "8", "--layers", "2", "--ngram-hash-buckets", "64",
        "--ngram-orders", "2,3,5", "--ngram-hash-dim", "16", "--epochs", "1",
        "--steps-per-epoch", "2", "--batch-per-domain", "2", "--eval-blocks", "2",
        "--save-snapshot", str(snapshot), "--snapshot-quant", "int8",
    ], check=True, stdout=subprocess.DEVNULL)
    base = [sys.executable, "-m", "nexus_expanse.cli"]
    report = json.loads(subprocess.check_output([*base, "verify", "--snapshot", str(snapshot)]))
    assert report["status"] == "PASS" and report["donor_forward_calls"] == 0
    restored = NexusExpanseUnified.restore(snapshot.read_bytes())
    assert restored.backbone.ngram.orders == (2, 3, 5)
    assert torch.count_nonzero(restored.backbone.ngram.gate) > 0
    command = [*base, "search-verified", "--snapshot", str(snapshot), "--device", "cpu",
               "--prompt-text", "prefix context\n2 + 3 =", "--max-bytes", "8", "--verifier", "arithmetic",
               "--candidates", "4", "--always-wake", "--no-episodic", "--seed", "63"]
    rows = [json.loads(subprocess.check_output(command + extra)) for extra in ([], ["--fast-kv-cache"])]
    for row in rows:
        row.pop("wall_ms")
    assert rows[1].pop("fast_kv_cache") is True
    assert rows[1].pop("fast_bf16_decode") is False
    assert rows[1].pop("kv_evict_stride") == 1
    assert rows[0] == rows[1] and rows[0]["donor_forward_calls"] == 0
