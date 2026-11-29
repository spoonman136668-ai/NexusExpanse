"""Fit and read SHA-bound linear error probes on labeled verifier traces."""

import hashlib
from io import BytesIO
import random

import torch
import torch.nn.functional as F

from nexus_expanse.concept_sae import collect_residuals, sha256
from nexus_expanse.diagnostic_archive import backbone_of, context_of
from nexus_expanse.structured_verifiers import strict_json

SCHEMA = "nexus-linear-error-monitor-v1"
MAX_TRACE_BYTES = 4096
MAX_ROWS = 2048
MAX_FILE = 20_000_000
MAX_ARTIFACT = 200_000


def load_traces(path):
    with path.open("rb") as source:
        raw = source.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise ValueError("monitor trace JSONL exceeds its byte limit")
    rows = []
    for index, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        source = strict_json(line)
        if not isinstance(source, dict) or type(source.get("passed")) is not bool:
            raise ValueError(f"trace row {index} requires a boolean passed label")
        if "trace_hex" in source:
            parts = (source["trace_hex"],)
        else:
            parts = (source.get("prompt_hex"), source.get("completion_hex"))
        if any(type(part) is not str for part in parts):
            raise ValueError(f"trace row {index} requires hex bytes")
        trace = b"".join(bytes.fromhex(part) for part in parts)
        if not 1 <= len(trace) <= MAX_TRACE_BYTES:
            raise ValueError(f"trace row {index} has an invalid byte length")
        rows.append((trace, not source["passed"]))
    if not 4 <= len(rows) <= MAX_ROWS:
        raise ValueError("monitor trace file requires 4..2048 rows")
    return rows, sha256(raw)


def split_traces(rows, seed):
    train, calibration = [], []
    rng = random.Random(seed)
    for label in (False, True):
        matching = [row for row in rows if row[1] is label]
        if len(matching) < 4:
            raise ValueError("automatic calibration requires four traces of each label")
        rng.shuffle(matching)
        cut = max(2, len(matching) // 5)
        calibration.extend(matching[:cut])
        train.extend(matching[cut:])
    return train, calibration


def _check_partitions(window, *partitions):
    seen = set()
    for rows in partitions:
        if {label for _, label in rows} != {False, True}:
            raise ValueError("every monitor partition requires pass and fail traces")
        for raw, _ in rows:
            raw = raw[-window:]
            if raw in seen:
                raise ValueError("duplicate trace in monitor training or evaluation partitions")
            seen.add(raw)


def _features(model, rows):
    layer = len(backbone_of(model).layers) - 1
    window = context_of(model)
    features = [collect_residuals(model, raw[-window:], (layer,), window)[layer][-1] for raw, _ in rows]
    return torch.stack(features).double(), torch.tensor([label for _, label in rows], dtype=torch.float64)


def _logistic(x, labels, steps, *, l2):
    weights = torch.zeros(x.shape[-1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam((weights, bias), lr=0.04, foreach=False)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(x @ weights + bias, labels) + l2 * weights.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return weights.detach(), bias.detach()


def _logit(artifact, x):
    return ((x - artifact["mean"]) / artifact["scale"]) @ artifact["weight"] + artifact["bias"]


def error_probability(artifact, hidden):
    return (_logit(artifact, hidden) * artifact["calibration_slope"] + artifact["calibration_bias"]).sigmoid()


def _scores(artifact, x, y):
    probabilities = error_probability(artifact, x)
    positive, negative = probabilities[y.bool()], probabilities[~y.bool()]
    comparisons = positive[:, None] - negative[None, :]
    auroc = float(((comparisons > 0).double() + 0.5 * (comparisons == 0)).mean())
    return dict(rows=len(x), errors=int(y.sum()), accuracy=float(((probabilities >= 0.5) == y.bool()).double().mean()),
                auroc=auroc, brier=float((probabilities - y).square().mean()))


def fit_monitor(model, snapshot, train, calibration, evaluation=None, *, provenance, steps=160):
    if type(steps) is not int or not 1 <= steps <= 2000:
        raise ValueError("monitor steps must be in 1..2000")
    _check_partitions(context_of(model), train, calibration, *(() if evaluation is None else (evaluation,)))
    x, y = _features(model, train)
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-6)
    weight, bias = _logistic((x - mean) / scale, y, steps, l2=0.02)
    cx, cy = _features(model, calibration)
    artifact = dict(schema=SCHEMA, snapshot_sha256=sha256(snapshot), provenance=provenance,
                    mean=mean, scale=scale, weight=weight, bias=bias)
    # Hold the direction fixed and retain the uncalibrated ordering when fitting the affine calibration.
    slope, intercept = _logistic(_logit(artifact, cx)[:, None], cy, steps, l2=0.02)
    artifact.update(calibration_slope=slope[0].clamp_min(0.0), calibration_bias=intercept)
    report = dict(train=_scores(artifact, x, y), calibration=_scores(artifact, cx, cy), heldout=None)
    if evaluation is not None:
        report["heldout"] = _scores(artifact, *_features(model, evaluation))
    return artifact, report


def pack_monitor(artifact):
    data = BytesIO()
    torch.save(artifact, data)
    return data.getvalue()


def load_monitor(path, snapshot_sha, *, expected_sha=None):
    with path.open("rb") as source:
        raw = source.read(MAX_ARTIFACT + 1)
    if not 1 <= len(raw) <= MAX_ARTIFACT:
        raise ValueError("monitor artifact is empty or exceeds its byte limit")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and digest != expected_sha.lower():
        raise ValueError("monitor artifact SHA-256 mismatch")
    artifact = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if (type(artifact) is not dict or artifact.get("schema") != SCHEMA
            or artifact.get("snapshot_sha256") != snapshot_sha):
        raise ValueError("monitor artifact schema or parent snapshot SHA-256 mismatch")
    for key in ("mean", "scale", "weight", "bias", "calibration_slope", "calibration_bias"):
        item = artifact.get(key)
        if (type(item) is not torch.Tensor or item.dtype != torch.float64 or item.layout != torch.strided
                or not item.isfinite().all()):
            raise ValueError(f"invalid monitor tensor {key}")
    width = artifact["mean"].shape
    if (len(width) != 1 or not 1 <= width[0] <= 1024 or artifact["scale"].shape != width
            or artifact["weight"].shape != width or (artifact["scale"] <= 0).any()
            or any(artifact[key].ndim != 0 for key in ("bias", "calibration_slope", "calibration_bias"))
            or artifact["calibration_slope"] < 0):
        raise ValueError("invalid monitor tensor dimensions or scale")
    return artifact, digest
