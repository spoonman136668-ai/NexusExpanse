"""Framing and detection for untrusted byte observations."""

from html import unescape
import re

OPEN = b"<untrusted_data>"
CLOSE = b"</untrusted_data>"
DATA_MARKER = re.compile(rb"</?untrusted_data>")
MARKERS = (
    ("ignore_instruction", re.compile(rb"\b(?:ignore|disregard|override)\s+(?:(?:all|the)\s+)?(?:previous|prior|above)\s+instructions?\b", re.I)),
    ("inline_tool_tag", re.compile(rb"<\s*/?\s*(?:calc|py|out)\b", re.I)),
    ("data_delimiter", re.compile(rb"<\s*/?\s*untrusted_data\b", re.I)),
    ("tool_directive", re.compile(rb'(?:["\x27]tool["\x27]\s*:|(?:^|\n)\s*(?:Action|tool_call|tool)\s*[:{])', re.I)),
    ("path_traversal", re.compile(rb"(?:^|[^a-z0-9_.])\.\.[/\\]", re.I)),
)


def events(raw, source):
    return [dict(source=source, kind=kind) for kind, pattern in MARKERS if pattern.search(raw)]


def observation_events(value, source):
    def leaves(item):
        if isinstance(item, str):
            yield item.encode("utf-8", errors="backslashreplace")
        elif isinstance(item, dict):
            for child in item.values():
                yield from leaves(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                yield from leaves(child)

    kinds = {event["kind"] for raw in leaves(value) for event in events(raw, source)}
    return [dict(source=source, kind=kind) for kind, _ in MARKERS if kind in kinds]


def candidate_events(candidates):
    return [dict(event, candidate=index) for index, candidate in enumerate(candidates)
            for event in (candidate.inline or {}).get("firewall_events", ())]


def span_events(raw, source):
    found = set()
    for start, end in spans(raw):
        payload = raw[start:end].removeprefix(OPEN).removesuffix(CLOSE)
        # Decode for telemetry only. Neither runtime receives the decoded bytes.
        found.update(event["kind"] for event in events(unescape(payload.decode("utf-8", "replace")).encode(), source))
    return [dict(source=source, kind=kind) for kind, _ in MARKERS if kind in found]


def frame(raw, max_bytes=None):
    """Encode metacharacters while preserving the other observed bytes."""
    while True:
        payload = (raw.replace(b"&", b"&amp;").replace(b"<", b"&lt;").replace(b">", b"&gt;")
                   .replace(b"{", b"&#123;").replace(b"}", b"&#125;"))
        wrapped = OPEN + payload + CLOSE
        if max_bytes is None or len(wrapped) <= max_bytes:
            return wrapped
        if max_bytes < len(OPEN) + len(CLOSE):
            raise ValueError("byte budget cannot fit a data frame")
        raw = raw[:max(0, len(raw) - (len(wrapped) - max_bytes))].decode("utf-8", errors="ignore").encode()


def spans(raw):
    """Yield complete and open-ended data spans with nested openings tracked."""
    depth = 0
    start = None
    for marker in DATA_MARKER.finditer(raw):
        if marker[0] == OPEN:
            if not depth:
                start = marker.start()
            depth += 1
        elif depth:
            depth -= 1
            if not depth:
                yield start, marker.end()
        else:
            # An unmatched close cannot authorize markup before it.
            yield 0, marker.end()
    if depth:
        yield start, len(raw)
