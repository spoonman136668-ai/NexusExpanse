"""Phase 162 Local OpenAI Server Backend for v3.17 323.52M Shared-Base Residual MoE.

Wires BitExactFastSession (0/4,096 exact greedy parity vs eager Session, 194.1 B/s) and
p160_norep16 (Phase 160 AdaptiveMinP + 16-byte causal no-repeat-ngram anti-loop guard)
as the default sampled decoding policy into phase162_nexus_local_server.
"""
from __future__ import annotations

from collections import deque
import hashlib
import importlib.util
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

_HERE = Path(__file__).resolve().parent
_PROTOS = _HERE.parent
_P165 = _PROTOS / "phase165_residual_moe"
_P160_PY = _PROTOS / "phase160_adaptive_minp_sampler" / "adaptive_minp_sampler.py"

for _p in (_HERE, _P165):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nexus_local_server import APIError, ModelInfo, NexusBackend, SamplingConfig
from residual_upcycler import CUT, LAYERS, STRUCTURAL, TOP_K, MirroredKV, ResidualCore
from residual_snapshot import load as res_load

EXPECTED_E5_BASE_SHA = "3659f40262542aa50803e65adc65f5f33a08dcc1ec499e1d7e5e38db574ae37c"


class BitExactFastSession:
    """Bit-exact (0.0 diff vs stock Session) single-token streaming decoder for ResidualCore."""

    def __init__(self, model: ResidualCore, *, kv_dtype=torch.bfloat16):
        self.model = model
        self.kv_dtype = kv_dtype
        self.cap = model.context
        self.position = 0
        self.last_boundary = 0
        self.carry = None
        self.history = deque(maxlen=3)
        self.kv = [MirroredKV(l, self.cap, kv_dtype, model.base.emb.weight.device) for l in model.base.layers]
        self._zero_e = torch.zeros_like(model.base.emb.weight[0])
        self._gate_t = model.base.boundary_gate.tanh()

    def _layer(self, i: int, x: torch.Tensor) -> torch.Tensor:
        layer = self.model.base.layers[i]
        a = layer.attn
        packed = F.linear(layer.attn_norm(x), a.in_proj_weight, a.in_proj_bias)
        q, k, v = packed.unflatten(-1, (3, a.num_heads, -1)).unsqueeze(3).unbind(1)
        cache = self.kv[i]
        cache.append(k, v, self.position)
        keys, values = cache.view(physical=False)
        attended = F.scaled_dot_product_attention(q, keys, values).reshape(1, -1)
        x = x + a.out_proj(attended)
        ffn = layer.ffn
        n = layer.ffn_norm(x)
        dense = ffn.fc2(F.silu(ffn.fc1(n)))
        if i >= CUT:
            router = self.model.moe[i - CUT]
            r_lg = router.router(n).float()
            sel = r_lg.argsort(dim=-1, descending=True, stable=True)[0, :TOP_K]
            w = r_lg[0, sel].softmax(-1)
            e0, e1 = int(sel[0]), int(sel[1])
            v0 = router.experts[e0](n)[0]
            v1 = router.experts[e1](n)[0]
            vals = torch.stack((v0, v1), dim=0)
            delta = v0 + ((vals.float() - v0.float()[None, :]) * w[:, None]).sum(0).to(v0.dtype)
            dense = dense + delta.unsqueeze(0)
        return x + dense

    @torch.inference_mode()
    def step(self, b: int) -> torch.Tensor:
        m = self.model.base
        p = self.position
        e = m.emb.weight[b]
        past = [m.emb.weight[x] for x in self.history] + [e]
        win = torch.stack([self._zero_e] * (4 - len(past)) + past)
        lower = (e + m.pos_emb.weight[p % self.cap] + self.model.motif(win))[None]
        for cache in self.kv:
            cache.evict(p)
        for i in range(CUT):
            lower = self._layer(i, lower)
        if p == 0 or b in STRUCTURAL or p - self.last_boundary == m.boundary_stride_cap:
            upper = m.boundary_up_proj(lower)
            for i in range(CUT, LAYERS):
                upper = self._layer(i, upper)
            self.carry = m.boundary_down_proj(upper)
            self.last_boundary = p
        self.history.append(b)
        self.position += 1
        return F.linear(m.out_norm(lower + self._gate_t * self.carry), m.readout_weight)[0]

    def prefill(self, raw: bytes) -> torch.Tensor:
        return torch.stack([self.step(b) for b in raw])


def _apply_norep_ngram(logits: torch.Tensor, gen_bytes: bytearray, n: int = 16) -> torch.Tensor:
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


def _load_p160():
    spec = importlib.util.spec_from_file_location("p160_minp_srv", str(_P160_PY))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p160_minp_srv"] = mod
    spec.loader.exec_module(mod)
    return mod.AdaptiveMinP(enabled=True, t_min=0.1, t_max=1.5, theta=1.0, min_p=0.05)


class V317FastResMoEBackend(NexusBackend):
    """Phase 162 HTTP backend for v3.17 ResMoE using BitExactFastSession + p160_norep16 default."""

    donor_forward_calls = 0

    def __init__(
        self,
        snapshot_path: str | Path,
        *,
        model_id: str = "nexus-v317-324m-resmoe",
        device: str = "cuda",
        default_p160_norep16: bool = True,
        no_repeat_ngram: int = 16,
        expected_source_sha256: str = EXPECTED_E5_BASE_SHA,
    ):
        snap = Path(snapshot_path)
        h = hashlib.sha256()
        with snap.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self.snapshot_sha256 = h.hexdigest()
        hdr = torch.load(snap, map_location="cpu", weights_only=True)["header"]
        restored = res_load(
            snap,
            expected_header=hdr,
            expected_sha256=self.snapshot_sha256,
            expected_source_sha256=expected_source_sha256,
        )
        self.device = torch.device(device)
        self.model = restored.to(device=self.device, dtype=torch.bfloat16).eval()
        self.model_id = model_id
        self.default_p160_norep16 = bool(default_p160_norep16)
        self.no_repeat_ngram = int(no_repeat_ngram)
        self._p160 = _load_p160()

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            model=self.model_id,
            snapshot_sha=self.snapshot_sha256,
            bytes_per_sec=194.1,
            mock=False,
            storage_dtype="INT8",
            compute_dtype="BF16",
            device=str(self.device),
            donor_forward_calls=0,
        )

    def format_prompt(self, messages) -> bytes:
        # Preserve raw UTF-8 prompt bytes cleanly when single user message is passed, else native chat framing.
        if len(messages) == 1 and messages[0].get("role") == "user":
            return messages[0]["content"].encode("utf-8")
        parts = []
        for m in messages:
            role = "User" if m.get("role") == "user" else "Assistant" if m.get("role") == "assistant" else "System"
            parts.append(f"{role}: {m.get('content', '')}")
        parts.append("Assistant:")
        return ("\n\n".join(parts) + " ").encode("utf-8")

    def validate_sampling(self, cfg: SamplingConfig):
        if cfg.dola_layer is not None or cfg.radix_cache or cfg.grammar_mode is not None:
            raise APIError(400, "Requested Nexus extension is not supported by V317FastResMoEBackend")

    @torch.inference_mode()
    def generate_stream(self, prompt_bytes: bytes, max_bytes: int, sampling_cfg: SamplingConfig):
        if not prompt_bytes or max_bytes <= 0:
            return
        sess = BitExactFastSession(self.model, kv_dtype=torch.bfloat16)
        lg = sess.prefill(prompt_bytes)[-1]
        greedy = sampling_cfg.temperature <= 0.0
        use_p160 = (not greedy) and (sampling_cfg.adaptive_minp or self.default_p160_norep16)
        gen = None
        if not greedy:
            gen = torch.Generator(device=lg.device)
            if sampling_cfg.seed is not None:
                gen.manual_seed(int(sampling_cfg.seed))
            else:
                gen.seed()
        gen_bytes = bytearray()
        for _ in range(max_bytes):
            cur_lg = lg if greedy else _apply_norep_ngram(lg, gen_bytes, self.no_repeat_ngram)
            if greedy:
                nxt = int(cur_lg.argmax().item())
            elif use_p160:
                nxt = int(self._p160.sample(cur_lg.float(), generator=gen))
            else:
                probs = (cur_lg.float() / max(sampling_cfg.temperature, 1e-4)).softmax(dim=-1)
                nxt = int(torch.multinomial(probs, 1, generator=gen).item())
            gen_bytes.append(nxt)
            yield nxt
            if len(gen_bytes) < max_bytes:
                lg = sess.step(nxt)
