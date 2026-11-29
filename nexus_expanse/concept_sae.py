"""Sparse concept dictionaries for causal, pre-normalization residuals."""

import hashlib
from io import BytesIO
import math
import re

import torch
import torch.nn.functional as F

from nexus_expanse.checkpoint_transport import ImportedSkill
from nexus_expanse.diagnostic_archive import backbone_of, context_of
from nexus_expanse.kv_cache import CausalKVCache

SCHEMA = "nexus-topk-sae-v1"
MAX_CORPUS = 16_384
MAX_FEATURES = 1024
MAX_SAE_BYTES = 16_000_000


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def resolve_layer(model, layer):
    count = len(backbone_of(model).layers)
    if layer is None:
        return count - 1
    if type(layer) is not int or not 0 <= layer < count:
        raise ValueError(f"layer must be in 0..{count - 1}")
    return layer


def resolve_window(model, window):
    if window is None:
        return min(128, context_of(model))
    if type(window) is not int or not 1 <= window <= context_of(model):
        raise ValueError(f"window must be in 1..{context_of(model)}")
    return window


class _ResidualCollector:
    decompose = False

    def __init__(self, layers):
        self.rows = {layer: [] for layer in layers}
        self.length = 0

    def begin(self, initial, length):
        self.length = length

    def addition(self, layer, name, residual, update):
        return residual

    def readout(self, logits):
        pass

    def residual(self, layer, residual):
        if layer in self.rows:
            self.rows[layer].append(residual.reshape(-1, residual.shape[-1])[:self.length].clone())
        return residual


@torch.inference_mode()
def collect_residuals(model, raw, layers, window):
    """Use the native neural path for independently reset raw-byte windows."""
    if not 1 <= len(raw) <= MAX_CORPUS:
        raise ValueError(f"diagnostic corpus must contain 1..{MAX_CORPUS} bytes")
    window = resolve_window(model, window)
    collector = _ResidualCollector(layers)
    if isinstance(model, ImportedSkill):
        for start in range(0, len(raw), window):
            tokens = torch.tensor([list(raw[start:start + window])])
            model(tokens, probe=collector)
        return {layer: torch.cat(rows) for layer, rows in collector.rows.items()}
    stream = model.stream
    previous = stream.probe
    stream.probe = collector
    try:
        for start in range(0, len(raw), window):
            chunk = raw[start:start + window]
            stream.reset()
            if isinstance(stream, CausalKVCache):
                stream.rebuild(chunk)
            else:
                for byte in chunk:
                    stream.append(byte)
    finally:
        stream.probe = previous
        model.reset_context()
    return {layer: torch.cat(rows) for layer, rows in collector.rows.items()}


def _topk(centered, encoder, bias, k):
    preactivation = F.linear(centered, encoder, bias)
    # Stable sorting settles an exact tie by the lower feature index.
    active = preactivation.argsort(dim=-1, descending=True, stable=True)[..., :k]
    values = F.softplus(preactivation.gather(-1, active)).clamp_min(torch.finfo(preactivation.dtype).tiny)
    return torch.zeros_like(preactivation).scatter(-1, active, values), preactivation


def encode(sae, residual):
    unscaled = (residual - sae["mean"]) / sae["scale"]
    return _topk(unscaled, sae["encoder"], sae["bias"], sae["top_k"])[0]


def feature_vector(sae, code, feature):
    return (sae["scale"] * code[feature]) * sae["decoder"][feature]


def fit_sae(model, snapshot_raw, corpus, *, layer=None, window=None, features=None, top_k=4, steps=250, seed=42):
    layer = resolve_layer(model, layer)
    window = resolve_window(model, window)
    features = min(MAX_FEATURES, backbone_of(model).dim * 2) if features is None else features
    if (type(features) is not int or not 1 <= features <= MAX_FEATURES
            or type(top_k) is not int or not 1 <= top_k <= features or type(steps) is not int
            or not 1 <= steps <= 10_000 or type(seed) is not int or not 0 <= seed < 2**63):
        raise ValueError("invalid SAE features, top-k, step count or seed")
    residual = collect_residuals(model, corpus, (layer,), window)[layer].clone()
    if not residual.isfinite().all():
        raise ValueError("nonfinite residuals in snapshot")
    mean = residual.mean(dim=0)
    centered = residual - mean
    scale = float(centered.square().mean().sqrt())
    scale = scale if scale > 0 else 1.0
    centered = centered / scale
    generator = torch.Generator().manual_seed(seed)
    width = residual.shape[-1]
    directions = F.normalize(torch.randn(features, width, generator=generator), dim=-1)
    decoder = torch.nn.Parameter(directions.clone())
    encoder = torch.nn.Parameter(directions.clone())
    bias = torch.nn.Parameter(torch.zeros(features))
    optimizer = torch.optim.Adam((encoder, decoder, bias), lr=0.012, foreach=False)
    for _ in range(steps):
        idx = torch.randint(len(centered), (min(128, len(centered)),), generator=generator)
        batch = centered[idx]
        codes, logits = _topk(batch, encoder, bias, top_k)
        reconstruct = codes @ decoder
        usage = logits.softmax(dim=-1).mean(dim=0)
        # Penalize a concentrated average soft assignment while fitting hard top-k codes.
        balance = (usage - 1.0 / features).square().sum() * features
        loss = (reconstruct - batch).square().mean() + 0.15 * balance
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            decoder.copy_(F.normalize(decoder, dim=-1))
    return dict(schema=SCHEMA, snapshot_sha256=sha256(snapshot_raw), corpus_sha256=sha256(corpus),
                layer=layer, window=window, top_k=top_k, features=features, steps=steps, seed=seed,
                fit_rows=len(corpus), scale=scale, mean=mean, encoder=encoder.detach(), bias=bias.detach(),
                decoder=decoder.detach())


def pack_sae(sae):
    data = BytesIO()
    torch.save(sae, data)
    return data.getvalue()


def load_sae(raw, model, snapshot_sha, *, expected_sha=None):
    if not 1 <= len(raw) <= MAX_SAE_BYTES:
        raise ValueError("SAE artifact is empty or exceeds the byte limit")
    if expected_sha is not None and sha256(raw) != expected_sha.lower():
        raise ValueError("SAE artifact SHA-256 mismatch")
    artifact = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if (type(artifact) is not dict or artifact.get("schema") != SCHEMA
            or artifact.get("snapshot_sha256") != snapshot_sha):
        raise ValueError("SAE artifact schema or parent snapshot SHA-256 mismatch")
    if not re.fullmatch(r"[0-9a-f]{64}", str(artifact.get("corpus_sha256"))):
        raise ValueError("invalid SAE corpus SHA-256")
    if artifact.get("layer") is None or artifact.get("window") is None:
        raise ValueError("SAE artifact requires a layer and a window")
    resolve_layer(model, artifact.get("layer"))
    resolve_window(model, artifact.get("window"))
    features, k, scale = (artifact.get(field) for field in ("features", "top_k", "scale"))
    if (type(features) is not int or not 1 <= features <= MAX_FEATURES or type(k) is not int
            or not 1 <= k <= features or type(scale) is not float or not math.isfinite(scale) or scale <= 0):
        raise ValueError("invalid SAE dimensions or scale")
    dim = backbone_of(model).dim
    for name, shape in dict(mean=(dim,), bias=(features,), encoder=(features, dim), decoder=(features, dim)).items():
        tensor = artifact.get(name)
        if (type(tensor) is not torch.Tensor or tensor.layout != torch.strided
                or tensor.dtype != torch.float32 or tensor.shape != shape or not tensor.isfinite().all()):
            raise ValueError(f"invalid SAE {name} tensor")
    return artifact


def _preview(raw):
    return "".join(char if char.isprintable() else f"\\u{{{ord(char):x}}}" for char in raw.decode("utf-8", "replace"))


@torch.inference_mode()
def inspect_sae(model, sae, corpus, *, top_spans=4, span_bytes=24):
    if (type(top_spans) is not int or not 1 <= top_spans <= 20
            or type(span_bytes) is not int or not 1 <= span_bytes <= 128):
        raise ValueError("invalid concept span limits")
    layer, window = sae["layer"], sae["window"]
    residual = collect_residuals(model, corpus, (layer,), window)[layer]
    codes = encode(sae, residual)
    predicted = (codes @ sae["decoder"]) * sae["scale"] + sae["mean"]
    sparse_counts = codes.count_nonzero(dim=1)
    feature_counts = codes.count_nonzero(dim=0).tolist()
    ranked = codes.argsort(dim=0, descending=True, stable=True)[:top_spans].T.tolist()
    features = []
    for feature, (count, offsets) in enumerate(zip(feature_counts, ranked, strict=True)):
        spans = []
        for end in offsets[:min(count, top_spans)]:
            start = max(end // window * window, end - span_bytes + 1)
            span = corpus[start:end + 1]
            spans.append(dict(start=start, end=end + 1, activation=float(codes[end, feature]),
                              hex=span.hex(), preview=_preview(span)))
        features.append(dict(id=feature, active_rows=count, sparsity=1.0 - count / len(corpus), spans=spans))
    return dict(layer=layer, window=window, rows=len(corpus), top_k=sae["top_k"],
                dead_latents=feature_counts.count(0), latent_count=sae["features"],
                min_active=int(sparse_counts.min()), max_active=int(sparse_counts.max()),
                reconstruction_mse=float((predicted - residual).double().square().mean()),
                mean_baseline_mse=float((sae["mean"] - residual).double().square().mean()),
                corpus_sha256=sha256(corpus), features=features)
