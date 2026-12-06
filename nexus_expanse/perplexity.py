"""Causal byte scores on explicitly separated routing prefixes and rated bytes."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from nexus_expanse.corpus_firewall import check_windows
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.structured_verifiers import strict_json
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import MAX_PROMPT


SCHEMA = "nexus-eval-perplexity-v1"
DOMAINS = ("math", "coding", "science", "prose", "tabular_json")
MAX_PACK_BYTES = 16 * 1024 * 1024
MAX_TARGET_BYTES = 64 * 1024
CHUNKED_TOKEN_BUDGET = 8192
BUILTIN = (
    ("math", "12 + 17 = 29\n41 - 19 = 22\n", "27 + 34 = 61\n18 * 3 = 54\n"),
    ("coding", "def square(x):\n    return x*x\n", "def negate(x):\n    return -x\n"),
    ("science", "Liquid water freezes at zero degrees Celsius.\n", "Copper conducts heat and electricity.\n"),
    ("prose", "The sailor folded the map as rain began.\n", "They waited by the stairs for the lights to return.\n"),
    ("tabular_json", '{"region":"west","volume":21}\n', '{"region":"north","volume":5}\n'),
)


@dataclass(frozen=True)
class ByteRatings:
    id: str
    domain: str
    prompt: bytes
    continuation: bytes


def builtin_bytes():
    return b"".join((json.dumps(dict(id=domain, domain=domain, prompt=prompt, continuation=target),
                                separators=(",", ":")) + "\n").encode()
                    for domain, prompt, target in BUILTIN)


def _bytes(row, field, limit):
    if (field in row) == (field + "_hex" in row):
        raise ValueError(f"specify exactly one of {field} or {field}_hex")
    value = row.get(field, row.get(field + "_hex"))
    if type(value) is not str:
        raise ValueError(f"{field} must be a string")
    data = value.encode("utf-8") if field in row else bytes.fromhex(value)
    if not 1 <= len(data) <= limit:
        raise ValueError(f"{field} must contain 1..{limit} bytes")
    return data


def load_pack(path=None, *, blocked=()):
    if path is None:
        raw = builtin_bytes()
    else:
        with Path(path).open("rb") as stream:
            raw = stream.read(MAX_PACK_BYTES + 1)
    if not 1 <= len(raw) <= MAX_PACK_BYTES:
        raise ValueError("invalid perplexity pack byte length")
    check_windows(blocked, raw)
    items, seen = [], set()
    for line_number, line in enumerate(raw.split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            row = strict_json(line)
            if type(row) is not dict or not isinstance(row.get("domain"), str) or row["domain"] not in DOMAINS:
                raise ValueError("expected an object with a known perplexity domain")
            name = row.get("id", f"row-{line_number}")
            if type(name) is not str or not 1 <= len(name) <= 256 or name in seen:
                raise ValueError("invalid or duplicate perplexity row id")
            prompt = _bytes(row, "prompt", MAX_PROMPT)
            target = _bytes(row, "continuation", MAX_TARGET_BYTES)
            check_windows(blocked, prompt + target)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"perplexity row {line_number}: {exc}") from exc
        items.append(ByteRatings(name, row["domain"], prompt, target))
        seen.add(name)
    if not items:
        raise ValueError("empty perplexity pack")
    return tuple(items), hashlib.sha256(raw).hexdigest()


def log_loss(model, row):
    model.reset_context()
    forecast = model.prefill(row.prompt, adapt=False)
    losses = []
    for position, byte in enumerate(row.continuation):
        probability = float(forecast.mixed[byte])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("invalid causal byte probability")
        losses.append(-math.log2(probability) if probability else math.inf)
        if position + 1 < len(row.continuation):
            forecast = model.step(byte, adapt=False)
    return math.fsum(losses)


def _window_logits(backbone, tokens):
    from nexus_expanse.core import NexusExpanseByteCore

    if (not isinstance(backbone, NexusExpanseByteCore) or backbone.boundary_gate is not None
            or backbone.holographic_modes):
        return backbone.forward_neural(tokens)[0]
    # Unified snapshots have fully open attention FFN gates. Scoring contiguous
    # rows can use the dense FFN directly without first doing a sparse gather.
    hidden = backbone.emb(tokens) + backbone.pos_emb.weight[:tokens.shape[1]]
    for layer in backbone.layers:
        attention = layer.attn.out_proj(layer.sdpa_context(layer.attn_norm(hidden)))
        hidden = hidden + attention
        ffn = layer.ffn
        hidden = hidden + ffn.fc2(F.silu(ffn.fc1(layer.ffn_norm(hidden))))
    return F.linear(backbone.out_norm(hidden), backbone.readout_weight)


@torch.inference_mode()
def chunked_log_loss(backbone, row, *, context):
    """Score each rated byte once in independent, non-overlapping causal windows."""
    if backbone.training or not row.prompt or not row.continuation:
        raise ValueError("chunked scoring requires an evaluation backbone and nonempty byte ranges")
    from nexus_expanse.core import NexusExpanseByteCore

    if isinstance(backbone, NexusExpanseByteCore) and any(
            layer.ffn.enable_skip and not bool(torch.isneginf(layer.ffn.tau_eval))
            for layer in backbone.layers):
        raise ValueError("chunked attention scoring requires fully open FFN gates")
    device = backbone.emb.weight.device
    raw = torch.frombuffer(bytearray(row.prompt + row.continuation), dtype=torch.uint8).to(device)
    first = len(row.prompt) - 1
    length = raw.numel() - 1
    batch_size = max(1, CHUNKED_TOKEN_BUDGET // context)
    total = torch.zeros((), dtype=torch.float64, device=device)
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        for start in range(first // context * context, length, batch_size * context):
            end = min(start + batch_size * context, length)
            count = end - start
            pad = (-count) % context
            inputs = F.pad(raw[start:end], (0, pad)).view(-1, context).long()
            targets = raw[start + 1:end + 1].long()
            logits = _window_logits(backbone, inputs).flatten(0, 1)[:count]
            first_rated = max(0, first - start)
            loss = F.cross_entropy(
                logits[first_rated:].float(), targets[first_rated:], reduction="none",
            )
            total += loss.sum(dtype=torch.float64)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
    bits = total.item() / math.log(2)
    if math.isnan(bits):
        raise ValueError("invalid chunked byte likelihood")
    return bits


def metrics(bits, count):
    bpb = bits / count
    return dict(bytes=count, negative_log2_likelihood=_json_number(bits), bpb=_json_number(bpb),
                byte_ppl=_power(bpb), eq_4b_token_ppl=_power(4 * bpb))


def _json_number(value):
    # JSON has no infinity. A zero-probability forecast gives infinite loss.
    return value if math.isfinite(value) else "Infinity"


def _power(bits):
    try:
        return _json_number(2.0 ** bits)
    except OverflowError:
        return "Infinity"


def evaluate(rows, *, snapshot=None, bank=None, route_mode="prompt_bpb", device="cpu",
             always_wake=False, no_episodic=False):
    if (snapshot is None) == (bank is None):
        raise ValueError("exactly one snapshot or specialist bank is required")
    losses, counts, routing = defaultdict(list), defaultdict(int), []
    with forbid_donor_forward() as guard:
        model = None
        for row in rows:
            if bank is not None:
                choice = bank.route(row.prompt, mode=route_mode, labels=(row.domain,), device=device,
                                    always_wake=always_wake, no_episodic=no_episodic)
                raw = bank.snapshot(choice)
                routing.append(dict(id=row.id, domain=row.domain, **choice.report()))
            else:
                raw = snapshot
            if model is None or bank is not None:
                model = NexusExpanseUnified.restore(raw, fast_decode=True, decode_device=device)
                model.no_episodic = no_episodic
                if always_wake:
                    model.reader.minimum_probability = 2.0
            losses[row.domain].append(log_loss(model, row))
            counts[row.domain] += len(row.continuation)
    report = dict(overall=metrics(math.fsum(bits for group in losses.values() for bits in group), sum(counts.values())),
                  domains={key: metrics(math.fsum(losses[key]), counts[key]) for key in DOMAINS if counts[key]},
                  donor_forward_calls=guard.donor_forward_calls)
    if bank is not None:
        report.update(specialist_bank_sha256=bank.sha256, routing=routing, route_mode=route_mode)
    else:
        report["snapshot_sha256"] = hashlib.sha256(snapshot).hexdigest()
    return report
