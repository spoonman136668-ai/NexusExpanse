"""Unit tests for Phase 161 + Phase 162 Radix KV server bridge (CPU mock + parity)."""
from pathlib import Path
import sys
import unittest
import torch

_DIR = Path(__file__).resolve().parent
_P161 = _DIR.parent / "phase161_radix_kv_prefix_cache"
sys.path.insert(0, str(_DIR))
sys.path.insert(0, str(_P161))

from radix_kv_prefix_cache import RadixKVPrefixCache


class TestRadixServerBridgeContract(unittest.TestCase):
    def test_radix_multiturn_reuse_and_exact_parity(self):
        cache = RadixKVPrefixCache(namespace="phase162/test", block_size=64, max_bytes=8 * 1024 * 1024)
        calls = []

        def fake_forward(suffix: bytes, past, start: int):
            calls.append((start, len(suffix)))
            # Deterministic byte-indexed tensor state
            full_len = start + len(suffix)
            prev = past[0][0] if start else torch.empty((1, 2, 0, 4), dtype=torch.float32)
            cur = torch.arange(start, full_len, dtype=torch.float32).view(1, 1, -1, 1).expand(1, 2, len(suffix), 4).contiguous()
            joined = torch.cat([prev, cur], dim=2)
            logits = joined[0, 0, start:, :4].sum(dim=-1, keepdim=True).expand(len(suffix), 256).clone()
            return logits, ((joined, joined.clone()),)

        prefix = b"A" * 128
        lg1, _, r1 = cache.prefill(prefix + b"turn1", fake_forward, namespace="phase162/test")
        lg2, _, r2 = cache.prefill(prefix + b"turn2", fake_forward, namespace="phase162/test")
        self.assertEqual(r1, 0)
        self.assertEqual(r2, 128)
        self.assertEqual(calls[1], (128, 5))
        # Exact parity vs cold prefill
        cold_cache = RadixKVPrefixCache(namespace="phase162/cold", block_size=64, max_bytes=8 * 1024 * 1024)
        lg_cold, _, _ = cold_cache.prefill(prefix + b"turn2", fake_forward, namespace="phase162/cold")
        self.assertTrue(torch.equal(lg2, lg_cold))


if __name__ == "__main__":
    unittest.main()
