"""Exact byte-window firewall for LiveBench and eval-ladder JSONL files."""

import hashlib
import json
from pathlib import Path

from benchmarks.dev_artifacts import digest
from nexus_expanse.livebench_eval import iter_jsonl
from scripts.prepare_gpu_corpus import GRAM_BYTES, grams


def _reference_bytes(value):
    if value is None:
        return
    if type(value) is str:
        yield value.encode("utf-8")
    else:
        for separators in (None, (",", ":")):
            yield json.dumps(value, ensure_ascii=False, separators=separators, allow_nan=False).encode()
        if type(value) in (list, dict):
            for item in (value.values() if type(value) is dict else value):
                yield from _reference_bytes(item)


def exclusion_windows(path, blocked=None):
    blocked = set() if blocked is None else blocked
    rows = 0
    for row in iter_jsonl(path):
        turns = row.get("turns", [])
        if type(turns) is not list or any(type(turn) is not str for turn in turns):
            raise ValueError("invalid LiveBench exclusion turns")
        fields = ("prompt", "task_prompt", "ground_truth", "answer", "solution",
                  "partial_solution", "remainder", "tests")
        if "suite" in row:
            fields += ("choices", "reference", "test_source", "reasoning", "canonical_solution",
                       "instruction_id_list", "kwargs", "spec")
        if not turns and type(row.get("prompt")) is not str:
            raise ValueError("LiveBench exclusion row requires a prompt or turns")
        for value in (*turns, *(row.get(field) for field in fields)):
            for raw in _reference_bytes(value):
                blocked.update(grams(raw))
        rows += 1
    if not rows:
        raise ValueError("empty LiveBench exclusion file")
    # Also check the literal bytes, including the windows across JSONL lines.
    with Path(path).open("rb") as source:
        tail = b""
        while chunk := source.read(64 * 1024):
            raw = tail + chunk
            blocked.update(grams(raw))
            tail = raw[-(GRAM_BYTES - 1):]
    return blocked, rows


def load_exclusions(paths):
    blocked, sources = set(), []
    for path in map(Path, paths):
        checksum = digest(path)
        _, rows = exclusion_windows(path, blocked)
        sources.append((path, checksum, rows))
    return blocked, sources


def exclusion_receipt(sources):
    if not sources:
        return None
    for path, checksum, _ in sources:
        if digest(path) != checksum:
            raise ValueError(f"exclusion input changed: {path}")
    checksum = sources[0][1] if len(sources) == 1 else hashlib.sha256(
        b"".join(bytes.fromhex(checksum) for _, checksum, _ in sources)).hexdigest()
    return dict(sha256=checksum, rows=sum(rows for _, _, rows in sources))
