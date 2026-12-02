"""Offline, append-only claim provenance and deterministic adjudication."""

from collections import defaultdict
from contextlib import closing
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sqlite3

from nexus_expanse.structured_verifiers import strict_json

MAX_CLAIMS = 4096
MAX_IMPORT_BYTES = 16 << 20
MAX_CONTEXT_BYTES = 4096
LABELS = ("VERIFIED", "DISPUTED", "RUMOR — UNCONFIRMED", "REFUTED")
FIELDS = {"claim_id", "entity", "attribute", "value", "timestamp", "source_id", "source_tier",
          "origin_ref", "cited_origin_id", "verifier_type"}


def _json(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _text(value, limit):
    try:
        valid = (type(value) is str and value.strip() and len(value.encode("utf-8")) <= limit)
    except UnicodeError:
        valid = False
    if not valid:
        raise ValueError(f"expected nonblank text of at most {limit} UTF-8 bytes")
    return value


def _validate(claim):
    if (type(claim) is not dict or FIELDS - claim.keys()
            or claim.keys() - FIELDS - {"evidence"}):
        raise ValueError("invalid claim fields")
    for field in ("claim_id", "entity", "attribute", "source_id", "origin_ref"):
        _text(claim[field], 256)
    if claim["cited_origin_id"] is not None:
        _text(claim["cited_origin_id"], 256)
    timestamp = _text(claim["timestamp"], 48)
    if not re.match(r"^\d{4}-\d{2}-\d{2}(?:T|$)", timestamp):
        raise ValueError("claim timestamp must be an ISO date or datetime")
    datetime.fromisoformat(timestamp)
    tier, value = claim["source_tier"], claim["value"]
    if type(tier) is not int or tier not in range(4):
        raise ValueError("source_tier must be 0..3")
    if type(value) is str:
        _text(value, 512)
    elif type(value) is int and value.bit_length() > 128:
        raise ValueError("claim integer exceeds 128 bits")
    elif type(value) is float and not math.isfinite(value):
        raise ValueError("claim number must be finite")
    elif type(value) not in (int, float, bool, type(None)):
        raise ValueError("claim value must be a string, number, boolean or null")
    kind = claim["verifier_type"]
    if kind not in ("none", "ast_math", "python_sandbox"):
        raise ValueError("unknown claim verifier_type")
    if kind == "none":
        if "evidence" in claim:
            raise ValueError("unverified claims do not use verifier evidence")
    else:
        _text(claim.get("evidence"), 4096)


def _hard_status(claim):
    kind = claim["verifier_type"]
    if kind == "none":
        return None
    value, evidence = claim["value"], claim["evidence"]
    if kind == "ast_math":
        from nexus_expanse.verified_search import make_verifier

        try:
            if "\n" in evidence or "\r" in evidence:
                raise ValueError("expected one arithmetic expression")
            verify = make_verifier("arithmetic", evidence.encode() + b"=")
            passed = type(value) is int and verify(str(value).encode()).passed
        except (ArithmeticError, ValueError):
            passed = False
    else:
        from nexus_expanse.python_fn_sandbox import run_function

        hits, error = run_function(evidence, None, ("claim_value", []), [([], value)],
                                   require_valid_syntax=True)
        passed = hits == 1 and error is None
    return "VERIFIED" if passed else "REFUTED"


def _lineage(claims):
    parents = {}
    for claim in claims:
        origin, citation = claim["origin_ref"], claim["cited_origin_id"]
        if parents.setdefault(origin, citation) != citation:
            raise ValueError("conflicting citation links for one origin_ref")
    return parents


def _roots(parents):
    roots = {}
    for start in parents:
        path = set()
        node = start
        while node in parents and node not in roots and node not in path:
            path.add(node)
            parent = parents[node]
            if parent is None:
                break
            node = parent
        if node in roots:
            root = roots[node]
        elif node in parents and parents[node] is not None:
            # A cyclic component has no independent source.
            root = None
        else:
            root = node
        roots.update(dict.fromkeys(path, root))
    return roots


def _anchors(group):
    hard = [claim for claim, status in group if status == "VERIFIED"]
    return hard or [claim for claim, status in group if status is None and claim["source_tier"] == 1
                    and claim["cited_origin_id"] is None]


def adjudicate(entries):
    """Return annotated claims and source calibration from immutable observations."""
    groups = defaultdict(list)
    for claim, hard in entries:
        groups[claim["entity"], claim["attribute"]].append((claim, hard))
    parents = _lineage(claim for claim, _ in entries)
    roots = _roots(parents)
    calibration = {claim["source_id"]: [0, 0] for claim, _ in entries}
    resolutions = {}
    for key, group in groups.items():
        anchors = _anchors(group)
        truths = {_json(claim["value"]) for claim in anchors}
        resolutions[key] = truths
        witnesses = {(roots[claim["origin_ref"]], claim["source_id"]) for claim in anchors}
        outcomes = {}
        for claim, hard in group:
            source, value = claim["source_id"], _json(claim["value"])
            if hard is None and len(truths) == 1:
                # A source's own primary record cannot give that source a hit.
                root = roots[claim["origin_ref"]]
                independent = any(other_root != root and other_source != source
                                  for other_root, other_source in witnesses)
                if independent:
                    hard = "VERIFIED" if value in truths else "REFUTED"
            if hard is not None:
                assertion = source, value
                outcomes[assertion] = outcomes.get(assertion, True) and hard == "VERIFIED"
        for (source, _), passed in outcomes.items():
            calibration[source][0] += passed
            calibration[source][1] += 1

    rows = []
    for key, group in groups.items():
        truths = resolutions[key]
        reports = defaultdict(set)
        eligible = defaultdict(set)
        for claim, hard in group:
            root = roots[claim["origin_ref"]]
            if hard == "REFUTED" or root is None or claim["source_tier"] not in (1, 2):
                continue
            value, source = _json(claim["value"]), claim["source_id"]
            reports[value].add((root, source))
            hits, resolved = calibration[source]
            if claim["source_tier"] == 2 and root in parents and hits == resolved:
                eligible[value].add((root, source))
        for claim, hard in group:
            value, root, source = _json(claim["value"]), roots[claim["origin_ref"]], claim["source_id"]
            independent = len({other_root for other_root, _ in reports[value]})
            if hard is not None:
                status = hard
            elif len(truths) == 1:
                status = "VERIFIED" if value in truths else "REFUTED"
            elif (value in truths or (claim["source_tier"] in (1, 2) and root is not None and
                                      any(other_value != value and other_root != root and other_source != source
                                          for other_value, pairs in reports.items()
                                          for other_root, other_source in pairs))):
                status = "DISPUTED"
            else:
                pairs = eligible[value]
                enough = len({root for root, _ in pairs}) >= 2 and len({source for _, source in pairs}) >= 2
                status = "VERIFIED" if enough else "RUMOR"
            hits, resolved = calibration[claim["source_id"]]
            row = {field: claim[field] for field in FIELDS}
            row.update(status=status, root_origin_id=root, independent_sources=independent,
                       calibration=dict(verified_hits=hits, total_resolved=resolved,
                                        score=hits / resolved if resolved else None))
            rows.append(row)
    return sorted(rows, key=lambda row: (row["timestamp"], row["claim_id"]))


class EpistemicStore:
    """A local SQLite store. Query opens the existing file in read-only mode."""

    def __init__(self, path):
        self.path = Path(path)

    def _connect(self, mode):
        return sqlite3.connect(f"{self.path.resolve().as_uri()}?mode={mode}", uri=True)

    @staticmethod
    def _entries(db):
        rows = db.execute("SELECT payload, hard_status FROM epistemic_claims ORDER BY claim_id LIMIT ?",
                          (MAX_CLAIMS + 1,)).fetchall()
        if len(rows) > MAX_CLAIMS:
            raise ValueError("epistemic store exceeds its claim limit")
        return [(strict_json(payload), status) for payload, status in rows]

    def ingest(self, claims):
        if not claims or len(claims) > MAX_CLAIMS:
            raise ValueError("ingest requires a nonempty bounded batch")
        for claim in claims:
            _validate(claim)
        try:
            with closing(self._connect("rwc")) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS epistemic_claims "
                           "(claim_id TEXT PRIMARY KEY, payload TEXT NOT NULL, hard_status TEXT)")
                current = {claim["claim_id"]: claim for claim, _ in self._entries(db)}
                new = []
                for claim in claims:
                    claim_id = claim["claim_id"]
                    if claim_id in current:
                        if _json(current[claim_id]) != _json(claim):
                            raise ValueError(f"claim_id already records a different assertion: {claim_id}")
                    else:
                        current[claim_id] = claim
                        new.append(claim)
                if len(current) > MAX_CLAIMS:
                    raise ValueError("epistemic store exceeds its claim limit")
                _lineage(current.values())
                db.executemany("INSERT INTO epistemic_claims VALUES (?, ?, ?)",
                               [(claim["claim_id"], _json(claim), _hard_status(claim)) for claim in new])
            return len(new)
        except sqlite3.Error as exc:
            raise ValueError(f"cannot ingest epistemic claims: {exc}") from exc

    def query(self, *, entity=None, attribute=None, task=None):
        try:
            with closing(self._connect("ro")) as db:
                rows = adjudicate(self._entries(db))
        except sqlite3.Error as exc:
            raise ValueError(f"cannot read epistemic claims: {exc}") from exc
        return [row for row in rows
                if (entity is None or row["entity"] == entity)
                and (attribute is None or row["attribute"] == attribute)
                and (task is None or re.search(r"(?<!\w)" + re.escape(row["entity"]) + r"(?!\w)", task, re.I))]


def read_claims_jsonl(path):
    with path.open("rb") as source:
        raw = source.read(MAX_IMPORT_BYTES + 1)
    if len(raw) > MAX_IMPORT_BYTES:
        raise ValueError("claim input exceeds its byte limit")
    claims = []
    for number, line in enumerate(raw.split(b"\n"), 1):
        if not line.strip():
            continue
        if len(claims) == MAX_CLAIMS:
            raise ValueError("claim input exceeds its row limit")
        try:
            claims.append(strict_json(line.decode("utf-8")))
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"invalid claim JSON on line {number}") from exc
    return claims


def render_epistemic_context(rows, max_bytes=MAX_CONTEXT_BYTES):
    """Render complete attributed rows and never cut a UTF-8 or provenance frame."""
    if type(max_bytes) is not int or not 0 <= max_bytes <= MAX_CONTEXT_BYTES:
        raise ValueError("invalid epistemic context byte budget")
    parts, remaining = [], max_bytes
    for label in LABELS:
        status = "RUMOR" if label.startswith("RUMOR") else label
        header = f"[{label}]\n".encode()
        for row in rows:
            if row["status"] != status:
                continue
            fields = ("claim_id", "entity", "attribute", "value", "source_id", "timestamp", "origin_ref")
            line = (_json({name: row[name] for name in fields}) + "\n").encode()
            if len(header) + len(line) <= remaining:
                parts.extend((header, line))
                remaining -= len(header) + len(line)
                header = b""
    return b"".join(parts)
