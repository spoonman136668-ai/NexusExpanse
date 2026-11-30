"""SHA-bound specialist routing over causal likelihood of observed prompt bytes."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re

import torch

from benchmarks.dev_artifacts import atomic_bytes
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.jepa import state_hash
from nexus_expanse.snapshot_io import read_snapshot, snapshot_checks
from nexus_expanse.structured_verifiers import strict_json
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verified_search import MAX_PROMPT, VerifiedByteSearch

SCHEMA = "nexus-specialist-bank-v1"
ROUTE_MODES = ("prompt_bpb", "explicit")
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_SPECIALISTS = 64
NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
SHA256 = re.compile(r"[0-9a-f]{64}")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _restore(raw, name, *, device="cpu", fast_decode=True):
    try:
        return NexusExpanseUnified.restore(raw, fast_decode=fast_decode, decode_device=device)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"specialist {name} requires a native unified snapshot") from exc


def _read(path, expected=None):
    if not path.is_file():
        raise ValueError(f"specialist path is not a regular file: {path}")
    return read_snapshot(path, NexusExpanseUnified.SNAPSHOT_LIMIT, expected)


def _relative(path, parent):
    try:
        return os.path.relpath(path, parent)
    except ValueError:  # Windows paths can reside on distinct drives.
        return str(path)


def _pack_member(name, path, parent):
    raw = _read(path)
    model = _restore(raw, name, fast_decode=False)
    neural_sha = state_hash(model.backbone)
    snapshot_checks(model)
    return dict(path=_relative(path, parent), snapshot_sha256=_sha(raw), neural_state_sha256=neural_sha)


def pack_bank(output, entries, *, default=None):
    """Verify each member on CPU and publish the manifest only after all checks pass."""
    output = Path(output)
    if not 1 <= len(entries) <= MAX_SPECIALISTS:
        raise ValueError(f"expected 1..{MAX_SPECIALISTS} specialists")
    sources = {}
    for entry in entries:
        name, equal, source = entry.partition("=")
        if not equal or not source or NAME.fullmatch(name) is None or name in sources:
            raise ValueError("expected unique --specialist name=path entries")
        sources[name] = Path(source).resolve(strict=True)
    default = min(sources) if default is None else default
    if default not in sources:
        raise ValueError("default specialist must name a bank member")
    with forbid_donor_forward() as guard:
        specialists = {name: _pack_member(name, path, output.parent.resolve())
                       for name, path in sorted(sources.items())}
    manifest = dict(schema=SCHEMA, default_specialist=default, specialists=specialists)
    raw = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("specialist bank exceeds its manifest size limit")
    atomic_bytes(output, raw)
    return dict(**manifest, specialist_bank_sha256=_sha(raw), donor_forward_calls=guard.donor_forward_calls)


@dataclass(frozen=True)
class Specialist:
    name: str
    path: Path
    snapshot_sha256: str
    neural_state_sha256: str


@dataclass(frozen=True)
class Route:
    specialist: Specialist
    method: str
    prompt_bpb: dict[str, float]

    def report(self):
        expert = self.specialist
        return dict(specialist=expert.name, snapshot_sha256=expert.snapshot_sha256,
                    neural_state_sha256=expert.neural_state_sha256, method=self.method,
                    prompt_bpb=self.prompt_bpb)


def _verify_state(model, member):
    if state_hash(model.backbone) != member.neural_state_sha256:
        raise ValueError(f"specialist {member.name} neural state SHA-256 mismatch")


def _release_cached_device_memory(device):
    if torch.device(device).type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def _prompt_bpb(member, prompt, *, device, always_wake, no_episodic):
    raw = _read(member.path, member.snapshot_sha256)
    model = _restore(raw, member.name, device=device)
    try:
        _verify_state(model, member)
        model.reset_context()
        model.no_episodic = no_episodic
        if always_wake:
            model.reader.minimum_probability = 2.0
        # The first byte uses a common uniform prior. Score later bytes before observing them.
        losses = [8.0]
        for previous, byte in zip(prompt, prompt[1:]):
            probability = float(model.step(previous, adapt=False).mixed[byte])
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError(f"specialist {member.name} returned an invalid prompt probability")
            losses.append(-math.log2(max(probability, 1e-300)))
        return math.fsum(losses) / len(prompt)
    finally:
        del model


@dataclass(frozen=True)
class SpecialistBank:
    members: dict[str, Specialist]
    default_specialist: str
    sha256: str

    def route(self, prompt, *, mode="prompt_bpb", labels=(), device="cpu", always_wake=False, no_episodic=False):
        if type(prompt) is not bytes or not 1 <= len(prompt) <= MAX_PROMPT:
            raise ValueError("expected a bounded raw-byte routing prompt")
        if mode not in ROUTE_MODES:
            raise ValueError("unknown specialist routing mode")
        if mode == "explicit":
            for name in labels:
                if name in self.members:
                    member = self.members[name]
                    with forbid_donor_forward():
                        _verify_state(_restore(_read(member.path, member.snapshot_sha256), name), member)
                    return Route(member, "explicit", {})
        scores = {}
        with forbid_donor_forward():
            for name, member in self.members.items():
                try:
                    scores[name] = _prompt_bpb(member, prompt, device=device, always_wake=always_wake,
                                               no_episodic=no_episodic)
                finally:
                    _release_cached_device_memory(device)
        name = min(scores, key=lambda key: (scores[key], key != self.default_specialist, key))
        return Route(self.members[name], "prompt_bpb", scores)

    def snapshot(self, route):
        member = route.specialist
        if self.members.get(member.name) != member:
            raise ValueError("routing decision does not belong to this bank")
        return _read(member.path, member.snapshot_sha256)


def load_bank(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError("specialist bank must be a regular file")
    with path.open("rb") as source:
        raw = source.read(MAX_MANIFEST_BYTES + 1)
    if not 1 <= len(raw) <= MAX_MANIFEST_BYTES:
        raise ValueError("invalid specialist bank size")
    obj = strict_json(raw)
    if (type(obj) is not dict or set(obj) != {"schema", "default_specialist", "specialists"}
            or obj["schema"] != SCHEMA or type(obj["specialists"]) is not dict
            or not 1 <= len(obj["specialists"]) <= MAX_SPECIALISTS):
        raise ValueError("invalid specialist bank manifest")
    members = {}
    parent = path.resolve().parent
    for name, row in sorted(obj["specialists"].items()):
        if (NAME.fullmatch(name) is None or type(row) is not dict
                or set(row) != {"path", "snapshot_sha256", "neural_state_sha256"}
                or type(row["path"]) is not str or not row["path"] or "\x00" in row["path"]
                or any(type(row[key]) is not str or SHA256.fullmatch(row[key]) is None
                       for key in ("snapshot_sha256", "neural_state_sha256"))):
            raise ValueError(f"invalid specialist manifest entry: {name}")
        members[name] = Specialist(name, parent / row["path"], row["snapshot_sha256"], row["neural_state_sha256"])
    default = obj["default_specialist"]
    if type(default) is not str or default not in members:
        raise ValueError("invalid default specialist")
    return SpecialistBank(members, default, _sha(raw))


class RoutedSearch:
    """Keep one selected snapshot in scope for one verifier task or agent rollout."""

    def __init__(self, bank, mode, **search_options):
        self.bank, self.mode, self.options = bank, mode, search_options

    @contextmanager
    def session(self, prompt, labels=(), *, monitor_factory=None):
        device = self.options["device"]
        route = self.bank.route(prompt, mode=self.mode, labels=labels, device=device,
                                always_wake=self.options["always_wake"], no_episodic=self.options["no_episodic"])
        engine = VerifiedByteSearch(self.bank.snapshot(route), expected_sha256=route.specialist.snapshot_sha256,
                                    monitor_factory=monitor_factory, **self.options)
        try:
            yield engine, route.report()
        finally:
            _release_cached_device_memory(device)

    def source(self):
        return dict(specialist_bank_sha256=self.bank.sha256, route_mode=self.mode)
