"""Opt in to exporting the five LiveBench Hub test splits as a local JSONL bundle."""

import argparse
from collections import Counter
from datetime import date, datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.dev_artifacts import publish_bundle
from nexus_expanse.livebench_eval import CATEGORIES, MAX_JSONL_LINE

FIELDS = (
    "question_id", "task", "subtask", "turns", "ground_truth", "instruction_id_list", "kwargs",
    "livebench_release_date", "livebench_removal_date", "release_date", "tests", "target_format",
    "answer", "solution", "partial_solution", "remainder", "task_prompt",
)
DATE_FIELDS = ("livebench_release_date", "livebench_removal_date", "release_date")


def iso_date(value):
    if not isinstance(value, str):
        formatter = getattr(value, "isoformat", None)
        value = formatter() if callable(formatter) else None
    error = "expected a LiveBench date or ISO timestamp"
    if not isinstance(value, str):
        raise ValueError(error)
    value = value.strip()
    try:
        if value[10:11] in ("T", " "):
            value = datetime.fromisoformat(value).date().isoformat()
        normalized = date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise ValueError(error) from exc
    if value != normalized:
        raise ValueError(error)
    return normalized


def normalize_row(category, row):
    if category not in CATEGORIES or type(row) is not dict or row.get("category", category) != category:
        raise ValueError("unexpected LiveBench category")
    key, turns = row.get("question_id"), row.get("turns")
    if (type(key) not in (str, int) or not 1 <= len(str(key)) <= 256
            or type(turns) is not list or not turns or any(type(t) is not str or not t for t in turns)):
        raise ValueError("invalid LiveBench question ID or turns")
    normalized = {name: row[name] for name in FIELDS if row.get(name) is not None}
    normalized["question_id"] = str(key)
    normalized["category"] = category
    for field in DATE_FIELDS:
        value = normalized.pop(field, None)
        if field != "livebench_release_date" and (value is None or (isinstance(value, str) and not value.strip())):
            continue
        if field == "release_date" and type(value) in (int, str):
            year = str(value).strip()
            if len(year) == 4 and year.isascii() and year.isdecimal() and 1900 <= int(year) <= 2100:
                normalized[field] = year
                continue
        normalized[field] = iso_date(value)
    return normalized


def write_export(out, sources, *, release=None, revisions=None):
    if release is not None:
        release = iso_date(release)
    out = Path(out)
    data, seen = bytearray(), set()
    by_category, dates = dict.fromkeys(CATEGORIES, 0), Counter()
    for category in CATEGORIES:
        for record in sources[category]:
            row = normalize_row(category, record)
            published = row["livebench_release_date"]
            if release is not None and published != release:
                continue
            key = row["question_id"]
            if key in seen:
                raise ValueError(f"duplicate LiveBench question ID: {key}")
            seen.add(key)
            line = (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
            if len(line) > MAX_JSONL_LINE:
                raise ValueError(f"LiveBench row exceeds the local JSONL limit: {key}")
            data.extend(line)
            by_category[category] += 1
            dates[published] += 1
    if not seen:
        raise ValueError("no LiveBench rows for the requested release")
    manifest = dict(schema="nexus-livebench-jsonl-v1", file=out.name, bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest(), rows=len(seen), rows_by_category=by_category,
                    release_date=release, rows_by_release=dict(sorted(dates.items())),
                    sources={c:dict(repo=f"livebench/{c}", split="test", revision=(revisions or {}).get(c))
                             for c in CATEGORIES})
    publish_bundle(out.parent, {out.name: data}, out.name + ".manifest.json", manifest)
    return manifest


def fetch(out, *, release=None):
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ValueError("Hub export requires the optional datasets and huggingface_hub packages") from exc
    api = HfApi()
    revisions = {category: api.dataset_info(f"livebench/{category}").sha for category in CATEGORIES}
    if any(not revision for revision in revisions.values()):
        raise ValueError("Hub did not return an immutable dataset revision")
    sources = {category: load_dataset(f"livebench/{category}", split="test", streaming=True, revision=revision)
               for category, revision in revisions.items()}
    return write_export(out, sources, release=release, revisions=revisions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release-date", help="include only rows introduced on this LiveBench release date")
    args = parser.parse_args(argv)
    try:
        release = iso_date(args.release_date) if args.release_date is not None else None
        manifest = fetch(args.out, release=release)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, allow_nan=False))


if __name__ == "__main__":
    main()
