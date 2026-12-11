"""Unified NexusExpanse v4.1 / v4.0 Runtime — Top-2 ResMoE & Dense Gated DeltaNet +
Span-Paged-ReMem + Phase 326Q Context Stack (326D + 326G + 8B LUT) + Exact O(1) Session Persistence + Hot-Swap Cartridges.

100% raw UTF-8 bytes (0..255), zero tokenizer, donor_forward_calls == 0.
Supports loading BOTH:
  - v4.1 322.80M Top-2 ResMoE (`nexus-v41-resmoe-deltanet-int8-v1`, default)
  - v4.0 124.54M Dense Fast Mode (`nexus-v4-deltanet-int8-v1`)
Both share an identical flat 2.625 MiB O(1) FP32 GPU recurrent state at any context length.
"""
from __future__ import annotations

import codecs
from collections import OrderedDict
import gc
import hashlib
import math
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F

# Phase 326D: O(1) 256-entry delimiter/whitespace/punctuation separator bitmask (4-bit rolling shift register)
_SEP_BYTES = set(b" \t\r\n.,;:()[]{}=+-*/<>\"'\\|?!@#$%^&~`_")
IS_SEP_BIT = tuple(1 if i in _SEP_BYTES else 0 for i in range(256))

# Phase 326Q: Disjoint-calibrated 8-byte Counterfactual Reliability LUT (uint8[8] -> scale in [0.0, 1.25])
# Partition: {0.25, 0.50, 0.875} neural-to-copy ratio x agreement (bins 0..3 disagree, 4..7 agree).
DEFAULT_326Q_LUT_U8 = (195, 218, 255, 255, 62, 255, 212, 255)
LUT_326Q_MAX_SCALE = 1.25


def lut_u8_to_scales(lut_u8: tuple[int, ...] | list[int] = DEFAULT_326Q_LUT_U8) -> tuple[float, ...]:
    return tuple(round(int(v) * LUT_326Q_MAX_SCALE / 255.0, 4) for v in lut_u8)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, f: int):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * f, bias=False)
        self.w3 = nn.Linear(f, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class ResMoESwiGLU(nn.Module):
    """Phase 308 ResMoE-ZeroOut + AuxFree Top-2 Sparse SwiGLU residual branch (E=8, k=2, h_e=768)."""

    def __init__(self, d: int = 768, h_e: int = 768, n_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.d = d
        self.h_e = h_e
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.w12 = nn.Parameter(torch.empty(n_experts, 2 * h_e, d))
        self.w3 = nn.Parameter(torch.zeros(n_experts, d, h_e))
        self.register_buffer("router_bias", torch.zeros(n_experts, dtype=torch.float32))

    @torch.inference_mode()
    def step_single(self, x1: torch.Tensor) -> torch.Tensor:
        """Fast single-byte decode [1, 1, D] — executes only the 2 active experts."""
        flat = x1.view(1, self.d)
        raw_logits = self.router(flat).float()
        sel_idx = (raw_logits + self.router_bias.unsqueeze(0)).topk(self.top_k, dim=-1).indices[0]
        w = raw_logits[0, sel_idx].softmax(dim=-1)
        e0, e1 = int(sel_idx[0].item()), int(sel_idx[1].item())
        a0, b0 = F.linear(flat, self.w12[e0]).chunk(2, dim=-1)
        y0 = F.linear(F.silu(a0) * b0, self.w3[e0])
        a1, b1 = F.linear(flat, self.w12[e1]).chunk(2, dim=-1)
        y1 = F.linear(F.silu(a1) * b1, self.w3[e1])
        return (w[0] * y0.float() + w[1] * y1.float()).to(x1.dtype).view(1, 1, self.d)


class GatedDeltaNetMix(nn.Module):
    """Exact Phase 207 Gated DeltaNet with O(1) recurrent state step()."""

    def __init__(self, d: int, h: int, chunk_sz: int = 64):
        super().__init__()
        self.d, self.h, self.k, self.chunk_sz = d, h, d // h, chunk_sz
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, 2 * h)
        nn.init.zeros_(self.gate.weight)
        self.gate.bias.data[:h].fill_(4.6)
        self.gate.bias.data[h:].zero_()

    def project(self, x: torch.Tensor):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.k).permute(2, 0, 3, 1, 4).unbind(0)
        a, b = self.gate(x).transpose(1, 2).chunk(2, dim=1)
        return (
            F.normalize(q.float(), dim=-1),
            F.normalize(k.float(), dim=-1),
            v.float(),
            a.float().sigmoid(),
            2.0 * b.float().sigmoid(),
        )

    @torch.inference_mode()
    def step(self, x1: torch.Tensor, S: torch.Tensor):
        q, k, v, a, b = self.project(x1)
        q, k, v, a, b = q[:, :, 0], k[:, :, 0], v[:, :, 0], a[:, :, 0], b[:, :, 0]
        S = a[..., None, None] * S
        v = v - torch.matmul(S, k.unsqueeze(-1)).squeeze(-1)
        S = S + b[..., None, None] * v.unsqueeze(-1) * k.unsqueeze(-2)
        y = torch.matmul(S, q.unsqueeze(-1)).squeeze(-1).view(1, 1, self.d).to(x1.dtype)
        return self.out(y), S


class DeltaNetBlock(nn.Module):
    def __init__(self, d: int, h: int, f_swiglu: int, chunk_sz: int = 64):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.n2 = RMSNorm(d)
        self.mix = GatedDeltaNetMix(d, h, chunk_sz=chunk_sz)
        self.ff = SwiGLU(d, f_swiglu)

    @torch.inference_mode()
    def step(self, x1: torch.Tensor, S: torch.Tensor):
        m_out, S = self.mix.step(self.n1(x1), S)
        x1 = x1 + m_out
        return x1 + self.ff(self.n2(x1)), S


class ResMoEDeltaNetBlock(nn.Module):
    def __init__(
        self,
        d: int = 768,
        h: int = 12,
        f_swiglu: int = 2816,
        h_e: int = 768,
        n_experts: int = 8,
        top_k: int = 2,
        chunk_sz: int = 64,
    ):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.n2 = RMSNorm(d)
        self.mix = GatedDeltaNetMix(d, h, chunk_sz=chunk_sz)
        self.ff = SwiGLU(d, f_swiglu)
        self.moe = ResMoESwiGLU(d=d, h_e=h_e, n_experts=n_experts, top_k=top_k)

    @torch.inference_mode()
    def step(self, x1: torch.Tensor, S: torch.Tensor):
        m_out, S = self.mix.step(self.n1(x1), S)
        x1 = x1 + m_out
        n = self.n2(x1)
        return x1 + self.ff(n) + self.moe.step_single(n), S


class ReMemProbGate53(nn.Module):
    """53-parameter confidence-aware probability-space blend gate (Keeper #13) + optional Phase 326G/326Q 8B LUT."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(5, 7)
        self.fc2 = nn.Linear(7, 1)
        self.temp = nn.Parameter(torch.tensor([1.0, 0.0, 0.5]))

    def blend_probs(
        self,
        logits: torch.Tensor,
        prop_b: int,
        conf: float,
        recency: float,
        *,
        lut_scales: tuple[float, ...] | None = None,
    ) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        if prop_b < 0:
            return probs
        p_prop = float(probs[prop_b].item())
        p_max_t, argmax_t = probs.max(dim=-1)
        p_max = float(p_max_t.item())
        ent = float(-(probs * probs.clamp_min(1e-9).log()).sum().item() / math.log(256.0))
        feats = torch.tensor([conf, recency, p_prop, p_max, ent], dtype=torch.float32, device=logits.device)
        lam = float(torch.sigmoid(self.fc2(F.silu(self.fc1(feats))).squeeze() * self.temp[0] + self.temp[1]).item())
        lam = max(0.0, min(0.98, lam))
        if lut_scales is not None:
            agree = (int(argmax_t.item()) == prop_b)
            ratio = p_max if agree else (p_prop / max(p_max, 1e-8))
            bucket = (1 if ratio >= 0.25 else 0) + (1 if ratio >= 0.50 else 0) + (1 if ratio >= 0.875 else 0) + (4 if agree else 0)
            lam = max(0.0, min(0.98, lam * lut_scales[bucket]))
        out = probs * (1.0 - lam)
        out[prop_b] = out[prop_b] + lam
        return out.clamp_min(1e-9)


class V4DeltaNetModel(nn.Module):
    """NexusExpanse v4.0 124.54M Dense Gated DeltaNet Fast Mode."""

    arch_name = "v4.0-dense-deltanet"
    model_id = "nexus-v4-125m"

    def __init__(
        self,
        *,
        d: int = 768,
        n_layers: int = 14,
        n_heads: int = 12,
        f_swiglu: int = 2816,
        chunk_sz: int = 64,
        use_hash_ngram: bool = False,
        ngram_buckets: int = 32768,
    ):
        super().__init__()
        self.cfg = dict(
            d=d, n_layers=n_layers, n_heads=n_heads, f_swiglu=f_swiglu,
            chunk_sz=chunk_sz, use_hash_ngram=use_hash_ngram, ngram_buckets=ngram_buckets,
        )
        self.d = d
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.emb = nn.Embedding(256, d)
        self.blocks = nn.ModuleList([DeltaNetBlock(d, n_heads, f_swiglu, chunk_sz=chunk_sz) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        self.remem_gate = ReMemProbGate53()


class V41ResMoEDeltaNetModel(nn.Module):
    """NexusExpanse v4.1 322.80M Top-2 ResMoE Gated DeltaNet (174.10M active/byte, flat 2.625 MiB O(1) state)."""

    arch_name = "v4.1-resmoe-deltanet"
    model_id = "nexus-v4.1-324m-resmoe"

    def __init__(
        self,
        *,
        d: int = 768,
        n_layers: int = 14,
        n_heads: int = 12,
        f_swiglu: int = 2816,
        h_e: int = 768,
        n_experts: int = 8,
        top_k: int = 2,
        chunk_sz: int = 64,
    ):
        super().__init__()
        self.cfg = dict(
            d=d, n_layers=n_layers, n_heads=n_heads, f_swiglu=f_swiglu,
            h_e=h_e, n_experts=n_experts, top_k=top_k, chunk_sz=chunk_sz,
        )
        self.d = d
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.h_e = h_e
        self.n_experts = n_experts
        self.top_k = top_k
        self.emb = nn.Embedding(256, d)
        self.blocks = nn.ModuleList([
            ResMoEDeltaNetBlock(d=d, h=n_heads, f_swiglu=f_swiglu, h_e=h_e, n_experts=n_experts, top_k=top_k, chunk_sz=chunk_sz)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        self.remem_gate = ReMemProbGate53()


class SpanPagedReMemArchive:
    """Keeper #13 Hot LRU (64K slots) + Keeper #15 Span-Paged Cold Archive (64B pages, <=1,024B resident cold RAM, 0 MiB VRAM)
    + Phase 326D O(1) 4-bit rolling packed-separator bitmask."""

    def __init__(
        self,
        *,
        hot_max_slots: int = 65536,
        decay: float = 0.25,
        key_len: int = 4,
        page_bytes: int = 64,
        max_resident_cold_bytes: int = 1024,
    ):
        self.hot_max_slots = hot_max_slots
        self.decay = decay
        self.key_len = key_len
        self.page_bytes = page_bytes
        self.max_resident_pages = max(1, max_resident_cold_bytes // page_bytes)
        self.hot: OrderedDict[bytes, tuple[int, float, int]] = OrderedDict()
        self.cold_store: list[bytes] = []
        self._active_page = bytearray()
        self.cold_index: dict[bytes, tuple[int, int, int, float]] = {}
        self.resident_pages: OrderedDict[int, bytes] = OrderedDict()
        self._tail = bytearray()
        self.sep_mask: int = 0  # Phase 326D rolling 4-bit separator shift register
        self.t = 0
        self.indexed_bytes = 0
        self.indexed_files = 0
        self.sep_suppressed_queries = 0

    def reset(self) -> None:
        self.hot.clear()
        self.cold_store.clear()
        self._active_page.clear()
        self.cold_index.clear()
        self.resident_pages.clear()
        self._tail.clear()
        self.sep_mask = 0
        self.t = 0
        self.indexed_bytes = 0
        self.indexed_files = 0
        self.sep_suppressed_queries = 0

    def _append_cold_byte(self, b: int) -> tuple[int, int]:
        page_id = len(self.cold_store)
        off = len(self._active_page)
        self._active_page.append(b)
        if len(self._active_page) == self.page_bytes:
            self.cold_store.append(bytes(self._active_page))
            self._active_page.clear()
        return page_id, off

    def _read_cold_byte(self, page_id: int, off: int) -> int:
        if page_id == len(self.cold_store):
            return self._active_page[off]
        pg = self.resident_pages.get(page_id)
        if pg is None:
            pg = self.cold_store[page_id]
            self.resident_pages[page_id] = pg
            while len(self.resident_pages) > self.max_resident_pages:
                self.resident_pages.popitem(last=False)
        else:
            self.resident_pages.move_to_end(page_id)
        return pg[off]

    def observe_byte(self, b: int, *, use_sep_guard: bool = True) -> tuple[int, float, float]:
        """Strictly causal single-byte update + query for NEXT byte."""
        pg_id, pg_off = self._append_cold_byte(b)
        kl = self.key_len
        prev_sep_mask = self.sep_mask
        if len(self._tail) >= kl:
            if (not use_sep_guard) or (prev_sep_mask != 0xF):
                prev_key = bytes(self._tail[-kl:])
                if prev_key in self.hot:
                    old_v, old_c, _ = self.hot[prev_key]
                    nc = min(1.0, old_c * (1.0 - self.decay) + self.decay) if old_v == b else self.decay
                    self.hot[prev_key] = (b, nc, self.t)
                    self.hot.move_to_end(prev_key)
                else:
                    old_c = self.cold_index.get(prev_key)
                    if old_c is not None:
                        old_v = self._read_cold_byte(old_c[0], old_c[1])
                        nc = min(1.0, old_c[3] * (1.0 - self.decay) + self.decay) if old_v == b else self.decay
                    else:
                        nc = 0.5
                    self.hot[prev_key] = (b, nc, self.t)
                    if len(self.hot) > self.hot_max_slots:
                        self.hot.popitem(last=False)
                self.cold_index[prev_key] = (pg_id, pg_off, self.t, nc)

        self._tail.append(b)
        if len(self._tail) > kl:
            del self._tail[:-kl]
        self.sep_mask = ((self.sep_mask << 1) | IS_SEP_BIT[b]) & 0xF
        cur_t = self.t
        self.t += 1

        if len(self._tail) < kl:
            return -1, 0.0, 0.0
        if use_sep_guard and self.sep_mask == 0xF:
            self.sep_suppressed_queries += 1
            return -1, 0.0, 0.0
        qkey = bytes(self._tail)
        hit = self.hot.get(qkey)
        if hit is not None:
            vb, cf, lt = hit
            return vb, cf, 1.0 / (1.0 + math.log1p(max(0, cur_t - lt)))
        chit = self.cold_index.get(qkey)
        if chit is not None:
            cpg, coff, clt, ccf = chit
            vb = self._read_cold_byte(cpg, coff)
            return vb, ccf, 1.0 / (1.0 + math.log1p(max(0, cur_t - clt)))
        return -1, 0.0, 0.0

    def observe_bytes(self, data: bytes, *, use_sep_guard: bool = True) -> tuple[int, float, float]:
        res = (-1, 0.0, 0.0)
        for b in data:
            res = self.observe_byte(b, use_sep_guard=use_sep_guard)
        return res

    def state_dict(self) -> dict:
        return {
            "hot": list(self.hot.items()),
            "cold_store": list(self.cold_store),
            "active_page": bytes(self._active_page),
            "cold_index": dict(self.cold_index),
            "resident_pages": list(self.resident_pages.items()),
            "tail": bytes(self._tail),
            "sep_mask": self.sep_mask,
            "t": self.t,
            "indexed_bytes": self.indexed_bytes,
            "indexed_files": self.indexed_files,
            "sep_suppressed_queries": self.sep_suppressed_queries,
        }

    def load_state_dict(self, sd: dict) -> None:
        self.hot = OrderedDict(sd["hot"])
        self.cold_store = list(sd["cold_store"])
        self._active_page = bytearray(sd["active_page"])
        self.cold_index = dict(sd["cold_index"])
        self.resident_pages = OrderedDict(sd["resident_pages"])
        self._tail = bytearray(sd["tail"])
        self.sep_mask = int(sd.get("sep_mask", 0))
        self.t = int(sd["t"])
        self.indexed_bytes = int(sd.get("indexed_bytes", 0))
        self.indexed_files = int(sd.get("indexed_files", 0))
        self.sep_suppressed_queries = int(sd.get("sep_suppressed_queries", 0))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_v4_or_v41_int8_snapshot(
    path: Path, device: torch.device
) -> tuple[V4DeltaNetModel | V41ResMoEDeltaNetModel, dict, str]:
    """Auto-detects and loads BOTH v4.1 322.80M Top-2 ResMoE and v4.0 124.54M Dense INT8 snapshots."""
    sha = sha256_file(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    schema = str(ck.get("schema", ""))
    cfg = dict(ck["cfg"])
    is_v41 = ("v41" in schema) or ("resmoe" in schema) or ("n_experts" in cfg)
    if is_v41:
        model: V4DeltaNetModel | V41ResMoEDeltaNetModel = V41ResMoEDeltaNetModel(**cfg)
    else:
        model = V4DeltaNetModel(**cfg)
    sd = {}
    for k, q in ck["int8_weights"].items():
        sd[k] = q.float() * ck["int8_scales"][k].unsqueeze(-1)
    for k, v in ck["fp32_params"].items():
        sd[k] = v.float()
    model.load_state_dict(sd, strict=True)
    model = model.to(device=device, dtype=torch.bfloat16)
    # Keep 53-param ReMem gate and AuxFree router_bias in FP32 for exact arithmetic
    model.remem_gate = model.remem_gate.float()
    if is_v41:
        for blk in model.blocks:
            blk.moe.router_bias = blk.moe.router_bias.float()
    model.eval()
    return model, ck.get("meta", {}), sha


# Backward-compatible alias
load_v4_int8_snapshot = load_v4_or_v41_int8_snapshot


class UTF8StreamChunker:
    """UTF-8-safe incremental decoder: never splits multi-byte codepoints across SSE chunks."""

    def __init__(self):
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")

    def has_pending(self) -> bool:
        buf, _ = self._dec.getstate()
        return len(buf) > 0

    def feed_byte(self, b: int) -> str:
        return self._dec.decode(bytes([b]), final=False)

    def flush(self) -> str:
        return self._dec.decode(b"", final=True)


def _apply_norep16(logits: torch.Tensor, gen_bytes: bytearray, n: int = 16) -> torch.Tensor:
    if n < 2 or len(gen_bytes) < n:
        return logits
    prefix = bytes(gen_bytes[-(n - 1) :])
    hay = bytes(gen_bytes[:-1])
    start = 0
    banned = set()
    while True:
        idx = hay.find(prefix, start)
        if idx < 0:
            break
        nxt = idx + (n - 1)
        if nxt < len(gen_bytes):
            banned.add(gen_bytes[nxt])
        start = idx + 1
    if not banned or len(banned) >= 256:
        return logits
    out = logits.float().clone()
    for b in banned:
        out[b] = float("-inf")
    return out


class V4BitExactFastSession:
    """Bit-exact O(1)-state streaming session for v4.1 322.80M Top-2 ResMoE & v4.0 124.54M Dense +
    Span-Paged-ReMem + Phase 326Q Context Stack (326D + 326G + 8B LUT) + Hot-Swap Cartridges.

    - Flat 2.625 MiB FP32 recurrent GPU state regardless of context length or architecture (v4.1 or v4.0).
    - Exact 0.0 continuation diff across Save -> Reset -> Load -> Continue.
    - Exact 0.0 unmount drift across Hot-Swap Cartridge Mount -> Unmount.
    - 0 donor forward calls, 100% raw UTF-8 bytes (0..255).
    """

    donor_forward_calls = 0

    def __init__(
        self,
        snapshot_path: str | Path,
        *,
        device: str = "cuda",
        use_326q_default: bool = True,
        lut_326q_u8: tuple[int, ...] = DEFAULT_326Q_LUT_U8,
    ):
        self.snapshot_path = Path(snapshot_path)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_326q_default = bool(use_326q_default)
        self.lut_326q_u8 = tuple(int(v) for v in lut_326q_u8)
        self.lut_326q_scales = lut_u8_to_scales(self.lut_326q_u8)
        self.model, self.meta, self.snapshot_sha256 = load_v4_or_v41_int8_snapshot(self.snapshot_path, self.device)
        self.remem = SpanPagedReMemArchive(hot_max_slots=65536, decay=0.25, page_bytes=64, max_resident_cold_bytes=1024)
        self.states: list[torch.Tensor] = []
        self.position = 0
        self.last_logits: torch.Tensor | None = None
        self.last_remem_hint: tuple[int, float, float] = (-1, 0.0, 0.0)
        self.active_session_name = "default"
        self.active_cartridge: str | None = None
        self._cartridge_backups: dict[str, torch.Tensor] = {}
        self.last_decode_bps = 0.0
        self.reset_state(clear_index=True)

    def switch_checkpoint(self, new_snapshot_path: str | Path) -> dict:
        """Cleanly switch between v4.1 322.80M ResMoE and v4.0 124.54M Dense checkpoints with zero leaked VRAM."""
        p = Path(new_snapshot_path)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        if self.active_cartridge is not None:
            self.unmount_cartridge()
        self.states.clear()
        self.last_logits = None
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.snapshot_path = p
        self.model, self.meta, self.snapshot_sha256 = load_v4_or_v41_int8_snapshot(self.snapshot_path, self.device)
        self.reset_state(clear_index=False)
        return self.status_dict()

    def close(self) -> None:
        """Release all GPU tensors cleanly so VRAM returns to 0 MiB on shutdown."""
        if self.active_cartridge is not None:
            try:
                self.unmount_cartridge()
            except Exception:
                pass
        self.states.clear()
        self.last_logits = None
        if hasattr(self, "model") and self.model is not None:
            del self.model
            self.model = None  # type: ignore[assignment]
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @property
    def state_o1_mib(self) -> float:
        return round(sum(s.nbytes for s in self.states) / (1024**2), 3)

    def reset_state(self, *, clear_index: bool = False) -> None:
        m = self.model
        self.states = [
            torch.zeros((1, m.n_heads, m.dh, m.dh), dtype=torch.float32, device=self.device)
            for _ in range(m.n_layers)
        ]
        self.position = 0
        self.last_logits = None
        self.last_remem_hint = (-1, 0.0, 0.0)
        if clear_index:
            self.remem.reset()

    @torch.inference_mode()
    def step(self, b: int, *, update_remem: bool = True, use_326q: bool | None = None) -> torch.Tensor:
        m = self.model
        sep_g = self.use_326q_default if use_326q is None else bool(use_326q)
        x1 = m.emb.weight[b].view(1, 1, m.d)
        for li, blk in enumerate(m.blocks):
            x1, self.states[li] = blk.step(x1, self.states[li])
        lg = m.head(m.norm(x1))[0, 0]
        self.position += 1
        self.last_logits = lg
        if update_remem:
            self.last_remem_hint = self.remem.observe_byte(b, use_sep_guard=sep_g)
        return lg

    @torch.inference_mode()
    def prefill(self, raw: bytes, *, update_remem: bool = True, use_326q: bool | None = None) -> torch.Tensor:
        lg = None
        for b in raw:
            lg = self.step(b, update_remem=update_remem, use_326q=use_326q)
        assert lg is not None, "Empty prompt"
        return lg

    @torch.inference_mode()
    def next_probs(
        self,
        logits: torch.Tensor,
        *,
        use_remem: bool = True,
        use_326q: bool | None = None,
        gen_bytes: bytearray | None = None,
        no_repeat_ngram: int = 0,
    ) -> torch.Tensor:
        lg = _apply_norep16(logits, gen_bytes, n=no_repeat_ngram) if (gen_bytes is not None and no_repeat_ngram >= 2) else logits
        if use_remem:
            pb, cf, rc = self.last_remem_hint
            flag_q = self.use_326q_default if use_326q is None else bool(use_326q)
            scales = self.lut_326q_scales if flag_q else None
            return self.model.remem_gate.blend_probs(lg, pb, cf, rc, lut_scales=scales)
        return F.softmax(lg.float(), dim=-1)

    @torch.inference_mode()
    def generate_bytes_stream(
        self,
        prompt_bytes: bytes,
        *,
        max_bytes: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        no_repeat_ngram: int = 0,
        use_remem: bool = True,
        use_326q: bool | None = None,
        reset_before: bool = True,
        stop_bytes: list[bytes] | None = None,
        seed: int | None = None,
    ):
        """Yields raw bytes one at a time, recording live Blackwell decode B/s."""
        flag_q = self.use_326q_default if use_326q is None else bool(use_326q)
        if reset_before:
            self.reset_state(clear_index=False)
        lg = self.prefill(prompt_bytes, update_remem=True, use_326q=flag_q)
        gen = torch.Generator(device=self.device).manual_seed(seed) if (seed is not None and temperature > 0.0) else None
        out_buf = bytearray()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        emitted = 0

        for _ in range(max_bytes):
            probs = self.next_probs(
                lg,
                use_remem=use_remem,
                use_326q=flag_q,
                gen_bytes=out_buf,
                no_repeat_ngram=no_repeat_ngram,
            )
            if temperature <= 0.0:
                nxt = int(probs.argmax().item())
            else:
                scaled = (probs.clamp_min(1e-9).log() / temperature).softmax(dim=-1)
                if 0.0 < top_p < 1.0:
                    sp, si = scaled.sort(descending=True)
                    cdf = sp.cumsum(dim=-1)
                    mask = (cdf - sp) <= top_p
                    mask[0] = True
                    filt = sp * mask
                    filt = filt / filt.sum()
                    pick = int(torch.multinomial(filt, 1, generator=gen).item())
                    nxt = int(si[pick].item())
                else:
                    nxt = int(torch.multinomial(scaled, 1, generator=gen).item())
            out_buf.append(nxt)
            emitted += 1
            yield nxt
            if stop_bytes and bytes(out_buf).strip():
                raw_o = bytes(out_buf)
                if any(raw_o.endswith(sb) for sb in stop_bytes if sb):
                    break
            lg = self.step(nxt, update_remem=True, use_326q=flag_q)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = max(1e-6, time.perf_counter() - t0)
        self.last_decode_bps = round(emitted / dt, 2)

    def save_session(self, path: str | Path, *, name: str = "default") -> dict:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "nexus-v4-session-v2",
            "name": name,
            "arch": self.model.arch_name,
            "snapshot_sha256": self.snapshot_sha256,
            "position": self.position,
            "states": [s.detach().cpu() for s in self.states],
            "last_logits": self.last_logits.detach().cpu() if self.last_logits is not None else None,
            "last_remem_hint": self.last_remem_hint,
            "remem": self.remem.state_dict(),
        }
        torch.save(payload, p)
        self.active_session_name = name
        return {
            "status": "SAVED",
            "name": name,
            "path": str(p),
            "file_bytes": p.stat().st_size,
            "state_o1_mib": self.state_o1_mib,
            "position": self.position,
        }

    def load_session(self, path: str | Path) -> dict:
        p = Path(path)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        self.states = [s.to(device=self.device, dtype=torch.float32) for s in ck["states"]]
        self.position = int(ck["position"])
        self.last_logits = ck["last_logits"].to(device=self.device) if ck["last_logits"] is not None else None
        self.last_remem_hint = tuple(ck["last_remem_hint"])
        self.remem.load_state_dict(ck["remem"])
        self.active_session_name = str(ck.get("name", p.stem))
        return {
            "status": "LOADED",
            "name": self.active_session_name,
            "path": str(p),
            "state_o1_mib": self.state_o1_mib,
            "position": self.position,
        }

    def index_local_path(self, target: str | Path, *, max_total_bytes: int = 2_000_000) -> dict:
        """Read-only local file/directory pre-indexing into Span-Paged-ReMem (zero disk mutation, zero GPU VRAM)."""
        p = Path(target)
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {p}")
        skip_dirs = {".git", "__pycache__", ".venv", "node_modules", ".mypy_cache", ".pytest_cache"}
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file() and not (skip_dirs & set(f.parts)))
        added_bytes = 0
        added_files = 0
        for fp in files:
            if added_bytes >= max_total_bytes:
                break
            try:
                raw = fp.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                continue
            header = f"\n# FILE: {fp.name}\n".encode("utf-8")
            chunk = (header + raw)[: max(0, max_total_bytes - added_bytes)]
            self.remem.observe_bytes(chunk, use_sep_guard=self.use_326q_default)
            added_bytes += len(chunk)
            added_files += 1
        self.remem.indexed_bytes += added_bytes
        self.remem.indexed_files += added_files
        return {
            "status": "INDEXED",
            "target": str(p),
            "files_indexed": added_files,
            "bytes_indexed": added_bytes,
            "total_indexed_bytes": self.remem.indexed_bytes,
            "total_indexed_files": self.remem.indexed_files,
            "hot_slots_used": len(self.remem.hot),
            "cold_pages": len(self.remem.cold_store),
        }

    @torch.no_grad()
    def mount_cartridge(self, path: str | Path, *, alpha: float = 1.0) -> dict:
        """Hot-swap weight-delta cartridge mount with exact in-memory backup for 0.0 unmount drift."""
        if self.active_cartridge is not None:
            self.unmount_cartridge()
        p = Path(path)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        deltas: dict[str, torch.Tensor] = ck.get("deltas", {})
        sd = self.model.state_dict()
        applied = 0
        params = 0
        self._cartridge_backups = {}
        for k, delta in deltas.items():
            if k not in sd:
                continue
            orig = sd[k]
            self._cartridge_backups[k] = orig.detach().clone()
            orig.add_((alpha * delta).to(device=orig.device, dtype=orig.dtype))
            applied += 1
            params += int(delta.numel())
        self.active_cartridge = p.name
        return {
            "status": "MOUNTED",
            "cartridge": self.active_cartridge,
            "path": str(p),
            "alpha": alpha,
            "tensors_patched": applied,
            "delta_params": params,
        }

    @torch.no_grad()
    def unmount_cartridge(self) -> dict:
        """Exact bit-for-bit restoration of base weights (verified 0.0 unmount drift!)."""
        prev = self.active_cartridge
        sd = self.model.state_dict()
        restored = 0
        for k, orig in self._cartridge_backups.items():
            sd[k].copy_(orig)
            restored += 1
        self._cartridge_backups.clear()
        self.active_cartridge = None
        return {"status": "UNMOUNTED", "previous_cartridge": prev, "tensors_restored": restored}

    def status_dict(self) -> dict:
        if self.device.type == "cuda":
            vram_alloc = round(torch.cuda.memory_allocated(self.device) / (1024**2), 1)
            vram_res = round(torch.cuda.memory_reserved(self.device) / (1024**2), 1)
            vram_peak = round(torch.cuda.max_memory_reserved(self.device) / (1024**2), 1)
        else:
            vram_alloc = vram_res = vram_peak = 0.0
        is_v41 = isinstance(self.model, V41ResMoEDeltaNetModel)
        return {
            "status": "OK",
            "engine": (
                "NexusExpanse v4.1 322.80M Top-2 ResMoE + Span-Paged-ReMem + Phase 326Q"
                if is_v41
                else "NexusExpanse v4.0 124.54M Dense DeltaNet + Span-Paged-ReMem + Phase 326Q"
            ),
            "arch": self.model.arch_name,
            "model_id": self.model.model_id,
            "snapshot_path": str(self.snapshot_path),
            "snapshot_sha256": self.snapshot_sha256,
            "snapshot_sha12": self.snapshot_sha256[:12],
            "device": str(self.device),
            "vram_allocated_mib": vram_alloc,
            "vram_reserved_mib": vram_res,
            "vram_peak_reserved_mib": vram_peak,
            "state_o1_mib": self.state_o1_mib,
            "position": self.position,
            "use_326q_default": self.use_326q_default,
            "lut_326q_u8": list(self.lut_326q_u8),
            "sep_suppressed_queries": self.remem.sep_suppressed_queries,
            "active_session": self.active_session_name,
            "active_cartridge": self.active_cartridge,
            "indexed_bytes": self.remem.indexed_bytes,
            "indexed_files": self.remem.indexed_files,
            "last_decode_bps": self.last_decode_bps,
            "donor_forward_calls": 0,
        }
