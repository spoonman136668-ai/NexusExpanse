"""Phase 161 + Phase 162 Radix KV Server Bridge (opt-in multi-turn prefix reuse, 0.0 parity).

Wraps native Phase 71 NexusExpanseUnified BoundaryKVCache with Phase 161 RadixKVPrefixCache
for zero-drift multi-turn TTFT acceleration inside phase162_nexus_local_server.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import torch

_P161 = Path(__file__).resolve().parent.parent / "phase161_radix_kv_prefix_cache"
if str(_P161) not in sys.path:
    sys.path.insert(0, str(_P161))

from radix_kv_prefix_cache import RadixKVPrefixCache


class RadixCachedNativeBackend:
    """Thread-safe single-stream native BoundaryKVCache prefill with optional Phase 161 Radix KV reuse."""

    donor_forward_calls = 0

    def __init__(self, snapshot_bytes: bytes, *, device: str = "cuda", enable_radix: bool = True,
                 block_size: int = 64, max_bytes: int = 64 * 1024 * 1024):
        from nexus_expanse.unified import NexusExpanseUnified

        self.snapshot_sha256 = hashlib.sha256(snapshot_bytes).hexdigest()
        self.rt = NexusExpanseUnified.restore(
            snapshot_bytes, fast_decode=True, decode_device=device,
            fast_kv_cache=True, fast_bf16_decode=True,
        )
        self.model = self.rt.backbone
        self.enable_radix = bool(enable_radix)
        self.namespace = f"phase162/radix-v1:{self.snapshot_sha256}:{device}"
        self.cache = RadixKVPrefixCache(namespace=self.namespace, block_size=block_size, max_bytes=max_bytes) if enable_radix else None

    @torch.no_grad()
    def prefill_next_logits(self, prompt: bytes) -> tuple[torch.Tensor, int]:
        """Prefill raw UTF-8 prompt bytes and return (final_logits, reused_prefix_bytes)."""
        if not isinstance(prompt, bytes) or not prompt:
            raise ValueError("nonempty raw bytes required")
        stream = self.rt.stream
        limit = stream.limit
        if not self.enable_radix or self.cache is None or len(prompt) >= limit:
            stream.reset()
            lg = None
            for b in prompt:
                lg = stream.append(b)
            return lg.detach().clone(), 0

        # Align sparse upper KV into byte-indexed tensors + carry slot for exact RadixKVPrefixCache storage
        n = len(prompt)
        cut = self.model.boundary_upper_start
        n_layers = len(self.model.layers)

        def forward(suffix: bytes, past, start: int):
            stream.reset()
            if start > 0:
                if len(past) != n_layers + 1:
                    raise ValueError("invalid radix state tuple")
                # Restore lower layers 0..cut-1 and upper boundary layers cut..n_layers-1
                bp = [i for i in range(start) if i == 0 or prompt[i] in (32, 10, 9, 13, 46, 44, 59, 58, 40, 41, 91, 93, 123, 125, 61, 43, 45, 42, 47, 60, 62)]
                # Use exact model boundary positions
                from nexus_expanse import boundary_compute as bc
                toks = torch.tensor([list(prompt[:start])], dtype=torch.long)
                bmask = bc.boundary_mask(toks, self.model.boundary_stride_cap)[0]
                bp = bmask.nonzero(as_tuple=False).squeeze(-1).tolist()
                stream.position = start
                stream.last_boundary = bp[-1]
                stream.boundary_positions.clear()
                stream.boundary_positions.extend(bp)
                weight = stream.model.emb.weight
                for li in range(n_layers):
                    k_full, v_full = past[li]
                    if li < cut:
                        dst_k, dst_v = stream.kv[li]
                        dst_k[:, :, :start].copy_(k_full.to(device=dst_k.device, dtype=dst_k.dtype))
                        dst_v[:, :, :start].copy_(v_full.to(device=dst_v.device, dtype=dst_v.dtype))
                    else:
                        idx_t = torch.tensor(bp, dtype=torch.long, device=k_full.device)
                        k_dev = k_full.index_select(2, idx_t).to(device=weight.device, dtype=weight.dtype).contiguous()
                        v_dev = v_full.index_select(2, idx_t).to(device=weight.device, dtype=weight.dtype).contiguous()
                        stream.kv[li] = (k_dev, v_dev)
                carry_full = past[-1][0]
                stream.upper_hidden = carry_full[:, :, start - 1, :].reshape(1, -1).to(device=weight.device, dtype=weight.dtype).contiguous()

            rows = []
            carry_steps = []
            for b in suffix:
                lg = stream.append(b)
                rows.append(lg)
                carry_steps.append(stream.upper_hidden.reshape(1, 1, 1, -1).detach().clone())

            # Assemble byte-aligned full state across all 0..n-1 bytes
            from nexus_expanse import boundary_compute as bc
            toks_all = torch.tensor([list(prompt)], dtype=torch.long)
            bp_all = bc.boundary_mask(toks_all, self.model.boundary_stride_cap)[0].nonzero(as_tuple=False).squeeze(-1).tolist()
            bp_t = torch.tensor(bp_all, dtype=torch.long, device=stream.kv[0][0].device)
            full_kv = []
            for li in range(n_layers):
                k, v = stream.kv[li]
                if li < cut:
                    full_kv.append((k[:, :, :n].detach().clone(), v[:, :, :n].detach().clone()))
                else:
                    sh = (k.shape[0], k.shape[1], n, k.shape[3])
                    ka = k.new_zeros(sh); va = v.new_zeros(sh)
                    ka.index_copy_(2, bp_t, k); va.index_copy_(2, bp_t, v)
                    full_kv.append((ka, va))
            if start > 0:
                prev_carry = past[-1][0].to(device=carry_steps[0].device, dtype=carry_steps[0].dtype)
                all_carry = torch.cat([prev_carry, torch.cat(carry_steps, dim=2)], dim=2)
            else:
                all_carry = torch.cat(carry_steps, dim=2)
            full_kv.append((all_carry, torch.zeros_like(all_carry)))
            return torch.stack(rows), tuple(full_kv)

        logits_last, _, reused = self.cache.prefill(prompt, forward, namespace=self.namespace)
        return logits_last.detach().clone(), int(reused)
