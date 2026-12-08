"""Phase 162B draft: native Phase 78b neural byte-cache adapter.

Native implementation with a typed HTTP bridge in Phase 162.
No HTTP framework, donor, tokenizer, or implicit chat template.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import importlib.util
import math
from pathlib import Path
import re
import threading
import subprocess

import torch

PHASE78B = "25e2ad46d1c22985653cb4abca13ed84c1da2baf"
PHASE78B_TREE = "280b8ddb077d8bc7d663be240e306aac70c96711"
MAX_BYTES = 4096  # native generate CLI limit at pinned revision
MAX_ANCHOR_BYTES = 16 * 1024 * 1024  # adapter-local resource limit


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError("expected an independently supplied SHA-256 hex digest")
    return value.lower()


def _native():
    # Refuse a different or locally modified runtime before importing it.
    spec = importlib.util.find_spec("nexus_expanse")
    if spec is None or spec.origin is None:
        raise RuntimeError("pinned Phase 78b runtime checkout is unavailable")
    root = Path(spec.origin).resolve().parent.parent
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    if (git("rev-parse", "HEAD") != PHASE78B or git("rev-parse", "HEAD^{tree}") != PHASE78B_TREE
            or git("status", "--porcelain", "--untracked-files=all")):
        raise RuntimeError("native runtime must be the clean pinned Phase 78b worktree")
    # These are actual pinned repository APIs, not guessed convenience methods.
    from nexus_expanse.snapshot_io import read_snapshot
    from nexus_expanse.unified import NexusExpanseUnified
    from nexus_expanse.boundary_compute import BoundaryKVCache
    from nexus_expanse.donor_assimilation import forbid_donor_forward
    from nexus_expanse.weight_surgery import Edit, edit_snapshots
    from nexus_expanse.byte_decode import nucleus_byte
    return read_snapshot, NexusExpanseUnified, BoundaryKVCache, forbid_donor_forward, Edit, edit_snapshots, nucleus_byte


def _weight_digest(module):
    """Exact tensor byte digest including persistent buffers, even for BF16."""
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        meta = repr((name, str(tensor.dtype), tuple(tensor.shape))).encode()
        digest.update(len(meta).to_bytes(8, "big"))
        digest.update(meta)
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class Sampling:
    dola_layer: int = -1
    temperature: float = 0.0
    seed: int = 42
    stop: tuple[str, ...] = ()


def _sampling(cfg):
    if isinstance(cfg, Sampling):
        cfg = {k: getattr(cfg, k) for k in Sampling.__dataclass_fields__}
    if not isinstance(cfg, Mapping):
        raise ValueError("sampling must be a mapping or adapter Sampling")
    if set(cfg) - set(Sampling.__dataclass_fields__):
        raise ValueError("unsupported sampling option")
    layer = cfg.get("dola_layer", -1)
    temperature = cfg.get("temperature", 0.0)
    seed = cfg.get("seed", 42)
    stop = cfg.get("stop", ())
    if type(layer) is not int or layer not in (-1, 10):
        raise ValueError("dola_layer must be -1 or 10")
    if type(temperature) not in (float, int) or not 0 <= temperature <= 10 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite in [0, 10]")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if isinstance(stop, str):
        stop = (stop,)
    if not isinstance(stop, (list, tuple)) or len(stop) > 16:
        raise ValueError("stop must contain at most 16 strings")
    if any(not isinstance(s, str) or not 1 <= len(s.encode("utf-8")) <= 1024 for s in stop):
        raise ValueError("stop strings must contain 1..1024 UTF-8 bytes")
    return Sampling(layer, float(temperature), seed, tuple(stop))


def _select(logits, cfg, rng, native_sampler=None):
    # Transfer only the 256-way score vector, not model tensors.
    scores = logits.detach().float().reshape(-1).cpu()
    if scores.shape != (256,) or torch.isnan(scores).any() or torch.isposinf(scores).any() or not torch.isfinite(scores).any():
        raise RuntimeError("invalid native next-byte logits")
    if cfg.temperature == 0:
        return int(scores.argmax())
    # Shift before division so very small temperatures cannot overflow positive.
    # CPU generator isolates RNG per request and works for CUDA logits as well.
    if native_sampler is not None:
        return native_sampler(scores, cfg.temperature, 1.0, rng)
    weights = ((scores - scores.max()) / cfg.temperature).softmax(-1)
    if not torch.isfinite(weights).all() or weights.sum() <= 0:
        raise RuntimeError("invalid sampling distribution")
    return int(torch.multinomial(weights, 1, generator=rng).item())


def _checked_file(path, expected):
    with Path(path).open("rb") as f:
        raw = f.read(MAX_ANCHOR_BYTES + 1)
    if not 2 <= len(raw) <= MAX_ANCHOR_BYTES or _sha(raw) != _digest(expected):
        raise ValueError("anchor length or SHA-256 mismatch")
    return raw


def _windows(raw):
    return (raw[i:i+32] for i in range(max(0, len(raw)-31)))


def _overlap(a, b):
    small, large = sorted((a, b), key=len)
    keys = set(_windows(small))
    return any(w in keys for w in _windows(large))


@dataclass(frozen=True)
class SurgeryPolicy:
    """Local operator configuration, never supplied by HTTP clients.

    score_fw128(snapshot_bytes, heldout_bytes) -> finite BPB, using the owner's
    frozen reference protocol. The actual fw128 scorer was not in the pinned
    tree; this is an explicit adapter callback, not a claimed native API.
    """
    projection_path: Path
    projection_sha256: str
    fw128_path: Path
    fw128_sha256: str
    edit_layers: tuple[int, ...]
    score_fw128: object
    scorer_id: str
    null_reg: float = 0.1


class NativeNexusBackend:
    def __init__(self, snapshot_path, snapshot_sha256, *, prompt_formatter,
                 device="auto", default_dola_layer=-1, enable_surgery_endpoint=False,
                 surgery_policy=None, expected_parameters=None, audit_weights=False, model_id=None):
        if not callable(prompt_formatter):
            raise ValueError("provide the verified SFT prompt formatter")
        if device not in ("auto", "cuda", "cpu"):
            raise ValueError("device must be auto, cuda or cpu")
        cuda = torch.cuda.is_available()
        if device == "cuda" and not cuda:
            raise RuntimeError("CUDA requested but unavailable")
        self.device = "cuda" if cuda and device != "cpu" else "cpu"
        self.bf16 = self.device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        self._lock = threading.Lock()
        self._formatter = prompt_formatter
        self._read, self._unified, self._boundary, self._guard, self._edit_type, self._edit, self._sampler = _native()
        expected = _digest(snapshot_sha256)
        self._raw = self._read(Path(snapshot_path), self._unified.SNAPSHOT_LIMIT, expected)
        if _sha(self._raw) != expected:
            raise ValueError("snapshot SHA-256 mismatch")
        self._initial_raw = self._raw
        self._source_sha = expected
        self._active_sha = expected
        self._audit_weights = bool(audit_weights)
        self._model_id = model_id or Path(snapshot_path).stem
        self._last_donor_calls = 0
        self._runtime = None
        self._mode = None
        self._failed = False
        self._policy = surgery_policy
        self._enabled = enable_surgery_endpoint is True
        self._parameters = expected_parameters
        if expected_parameters is not None and (type(expected_parameters) is not int or expected_parameters <= 0):
            raise ValueError("expected_parameters must be a positive exact count")
        if self._enabled:
            self._prepare_policy(surgery_policy)
        elif surgery_policy is not None:
            raise ValueError("surgery policy supplied while endpoint disabled")
        mode = _sampling({"dola_layer": default_dola_layer}).dola_layer
        with self._guard() as guard:
            self._runtime = self._restore(self._raw, mode)
            if guard.donor_forward_calls != 0:
                raise RuntimeError("donor execution during restore")
        self._mode = mode
        self._default_mode = mode

    def _prepare_policy(self, p):
        if not isinstance(p, SurgeryPolicy) or not callable(p.score_fw128) or not p.scorer_id:
            raise ValueError("surgery requires an owner-pinned fw128 scorer and inputs")
        if (not isinstance(p.edit_layers, tuple) or len(p.edit_layers) < 2 or
                any(type(i) is not int or i < 0 for i in p.edit_layers) or
                tuple(sorted(set(p.edit_layers))) != p.edit_layers):
            raise ValueError("surgery requires at least two increasing unique layers")
        if not math.isfinite(p.null_reg) or p.null_reg <= 0:
            raise ValueError("invalid null_reg")
        self._projection = _checked_file(p.projection_path, p.projection_sha256)
        self._heldout = _checked_file(p.fw128_path, p.fw128_sha256)
        if len(self._projection) > 1024 * 1024:
            raise ValueError("projection anchor exceeds 1 MiB adapter limit")
        if self._projection == self._heldout or _overlap(self._projection, self._heldout):
            raise ValueError("projection and held-out anchors overlap")

    def _restore(self, raw, mode):
        model = self._unified.restore(raw, fast_decode=True, decode_device=self.device,
                                      fast_kv_cache=True, fast_bf16_decode=self.bf16,
                                      dola_layer=mode, cache_dola=True)
        if model.snapshot_quant != "int8" or not isinstance(model.stream, self._boundary):
            raise ValueError("requires a native INT8 boundary snapshot")
        if model.stream.model.emb.weight.dtype != (torch.bfloat16 if self.bf16 else torch.float32):
            raise RuntimeError("unexpected native decode precision")
        if model.backbone.training or model.stream.model.training:
            raise RuntimeError("restore returned a training model")
        count = sum(p.numel() for p in model.backbone.parameters())
        if self._parameters is not None and count != self._parameters:
            raise ValueError("snapshot parameter count mismatch")
        model.no_episodic = True
        model.reset_context()
        return model

    @staticmethod
    def _weights(model):
        canonical = _weight_digest(model.backbone)
        active = canonical if model.stream.model is model.backbone else _weight_digest(model.stream.model)
        return canonical, active

    @staticmethod
    def _versions(model):
        # O(number of tensors), no device-to-host tensor copies. Not a byte hash.
        modules = (model.backbone,) if model.stream.model is model.backbone else (model.backbone, model.stream.model)
        return tuple((name, id(t), t._version) for module in modules
                     for name, t in list(module.named_parameters()) + list(module.named_buffers()))

    def _healthy(self):
        if self._failed:
            raise RuntimeError("backend quarantined after a generation integrity failure")

    def model_info(self):
        with self._lock:
            self._healthy()
            return {"id": self._model_id, "snapshot_sha256": self._active_sha,
                    "source_sha256": self._source_sha, "snapshot_quant": "int8",
                    "device": self.device, "decode_dtype": "bf16" if self.bf16 else "fp32",
                    "parameters": sum(p.numel() for p in self._runtime.backbone.parameters()),
                    "native_revision": PHASE78B, "dola_layers": [-1, 10],
                    "donor_forward_calls": self._last_donor_calls, "surgery_enabled": self._enabled}

    def format_prompt(self, messages):
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        for message in messages:
            if not isinstance(message, Mapping) or message.get("role") not in ("system", "user", "assistant") or not isinstance(message.get("content"), str):
                raise ValueError("unsupported chat message")
        prompt = self._formatter(messages)
        if not isinstance(prompt, bytes) or not 1 <= len(prompt) <= MAX_BYTES:
            raise ValueError("formatter must return 1..4096 raw UTF-8 bytes")
        prompt.decode("utf-8", errors="strict")
        return prompt

    def validate_sampling(self, cfg):
        if isinstance(cfg, Mapping):
            cfg = dict(cfg)
            cfg.setdefault("dola_layer", self._default_mode)
        return _sampling(cfg)

    def _ensure_mode(self, mode):
        if mode != self._mode:
            # Drop old device cache before a potentially expensive mode switch.
            self._runtime = None
            self._mode = None
            self._runtime = self._restore(self._raw, mode)
            self._mode = mode

    def generate_stream(self, prompt_bytes, max_bytes, cfg):
        """Yield bytes chunks. Stop delimiters are withheld, never decoded here.

        Serialize requests/surgery for the duration of the generator. Consumer
        must exhaust or close on disconnect on the same thread that iterates.
        No global RNG mutation, adaptation, or auxiliary forecast mixing.
        """
        cfg = self.validate_sampling(cfg)
        if not isinstance(prompt_bytes, bytes) or not 1 <= len(prompt_bytes) <= MAX_BYTES:
            raise ValueError("prompt must contain 1..4096 bytes")
        if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_BYTES:
            raise ValueError("max_bytes must be in 1..4096")
        stops = tuple(s.encode("utf-8") for s in cfg.stop)
        rng = torch.Generator(device="cpu").manual_seed(cfg.seed)
        pending = bytearray()
        with self._lock:
            self._healthy()
            try:
                with self._guard() as guard:
                    self._ensure_mode(cfg.dola_layer)
                    model = self._runtime
                    check = self._weights if self._audit_weights else self._versions
                    before = check(model)
                    try:
                        model.reset_context()
                        with torch.inference_mode():
                            for byte in prompt_bytes:
                                logits = model.stream.append(byte)
                        for _ in range(max_bytes):
                            with torch.inference_mode():
                                byte = _select(logits, cfg, rng, self._sampler)
                                logits = model.stream.append(byte)
                            if guard.donor_forward_calls != 0:
                                raise RuntimeError("donor execution during generation")
                            pending.append(byte)
                            matched = [s for s in stops if pending.endswith(s)]
                            if matched:
                                longest = max(matched, key=len)
                                if len(pending) > len(longest):
                                    yield bytes(pending[:-len(longest)])
                                return
                            keep = max((n for s in stops for n in range(1, min(len(s)-1, len(pending))+1)
                                        if pending.endswith(s[:n])), default=0)
                            ready = len(pending)-keep
                            if ready:
                                chunk = bytes(pending[:ready])
                                del pending[:ready]
                                yield chunk
                        if pending:
                            yield bytes(pending)
                    finally:
                        after = check(model)
                        self._last_donor_calls = guard.donor_forward_calls
                        if after != before or guard.donor_forward_calls != 0:
                            raise RuntimeError("generation integrity violation: weight mutation or donor execution")
                        model.reset_context()
            except GeneratorExit:
                raise
            except BaseException:
                self._failed = True
                raise

    @contextmanager
    def stage_surgery(self, edits):
        """Stage native protected INT8 edit; expose a guarded commit callback.

        Source checkpoint is immutable. Commit is an in-process atomic pointer
        swap only; no file overwrite, Git mutation, or automatic persistence.
        """
        with self._lock:
            self._healthy()
            if not self._enabled:
                raise PermissionError("surgery endpoint disabled")
            p = self._policy
            if not isinstance(edits, list) or not 1 <= len(edits) <= 256:
                raise ValueError("expected 1..256 edits")
            native_edits = []
            for item in edits:
                if not isinstance(item, Mapping) or set(item) != {"prompt", "target"} or any(not isinstance(item[k], str) or not item[k] for k in ("prompt", "target")):
                    raise ValueError("edits require nonempty prompt and target strings")
                prompt, target = item["prompt"].encode(), item["target"].encode()
                if len(prompt)+len(target)-1 > self._runtime.max_seq_len:
                    raise ValueError("edit exceeds native context")
                if _overlap(prompt+target, self._heldout):
                    raise ValueError("edit overlaps held-out fw128")
                native_edits.append(self._edit_type(prompt, target))
            if len({e.prompt for e in native_edits}) != len(native_edits):
                raise ValueError("duplicate edit prompts")
            previous = self._raw
            active_weights = self._weights(self._runtime)
            with self._guard() as guard:
                candidate, report = self._edit(previous, native_edits, self._projection,
                    edit_layers=p.edit_layers, null_reg=p.null_reg, device=self.device,
                    target_steps=28, compare_unconstrained=False)["protected"]
                if (type(candidate) is not bytes or not isinstance(report, Mapping) or
                        report.get("protected") is not True or report.get("target_steps") != 28 or
                        report.get("edit_layers") != list(p.edit_layers) or
                        report.get("donor_forward_calls") != 0 or report.get("exact_state") is not True or
                        report.get("int8_repack_exact") is not True or
                        report.get("source_sha256") != _sha(previous) or
                        report.get("anchor_sha256") != _sha(self._projection) or
                        report.get("snapshot_sha256") != _sha(candidate)):
                    raise RuntimeError("native surgery custody/verification failed")
                def score(raw):
                    v = p.score_fw128(raw, self._heldout)
                    if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                        raise RuntimeError("invalid fw128 score")
                    return Decimal(str(v))
                initial = score(self._initial_raw)
                baseline = initial if previous == self._initial_raw else score(previous)
                staged = score(candidate)
                drift = staged-initial
                incremental = staged-baseline
                result = {"committed": False, "fw128_baseline_bpb": float(initial), "fw128_bpb": float(staged),
                          "fw128_drift": float(drift), "incremental_drift": float(incremental),
                          "fw128_sha256": _sha(self._heldout), "scorer_id": p.scorer_id,
                          "candidate_sha256": _sha(candidate), "source_sha256": _sha(previous),
                          "donor_forward_calls": guard.donor_forward_calls}
                if guard.donor_forward_calls != 0:
                    raise RuntimeError("donor execution during surgery")
                if self._weights(self._runtime) != active_weights:
                    self._failed = True
                    raise RuntimeError("active weight mutation during surgery")
                if max(drift, incremental) > Decimal("0.01"):
                    yield dict(result, reason="FW128_DRIFT_EXCEEDED"), None
                    return
                staged_runtime = self._restore(candidate, self._mode)
                if guard.donor_forward_calls != 0:
                    raise RuntimeError("donor execution during staged restore")
            # Exit donor guard successfully before publication. Old runtime stays
            # alive until candidate is fully restored; VRAM capacity must be tested.
            if self._weights(self._runtime) != active_weights:
                self._failed = True
                raise RuntimeError("active weight mutation during surgery")
            live = True
            def commit():
                if not live or result["committed"]:
                    raise RuntimeError("expired or already committed surgery")
                self._raw, self._runtime = candidate, staged_runtime
                self._active_sha = result["candidate_sha256"]
                result.update(committed=True, reason="FW128_GUARD_PASSED")
            try:
                yield result, commit
            finally:
                live = False

    def apply_surgery(self, edits):
        with self.stage_surgery(edits) as (result, commit):
            if commit is not None:
                commit()
            return result
