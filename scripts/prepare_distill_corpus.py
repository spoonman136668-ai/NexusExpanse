"""Pack whole reasoning and code records with exact byte-window separation."""

import argparse
from contextlib import closing
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.dev_artifacts import digest, publish_bundle
from nexus_expanse.livebench_eval import iter_jsonl
from scripts.prepare_gpu_corpus import GRAM_BYTES, assert_disjoint, grams
from scripts.prepare_real_corpus import train_documents

MAX_HUB_ROWS = 100_000


def hub_rows(spec):
    repo, separator, config = spec.partition(":")
    if not repo or (separator and not config):
        raise ValueError("expected a Hub dataset as repo or repo:config")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ValueError("Hub inputs require the optional datasets package") from exc
    yield from load_dataset(repo, config or None, split="train", streaming=True)


def reference_bytes(value):
    if value is None:
        return
    if type(value) is str:
        yield value.encode("utf-8")
    else:
        for separators in (None, (",", ":")):
            yield json.dumps(value, ensure_ascii=False, separators=separators, allow_nan=False).encode()
        if type(value) in (list, dict):
            for item in (value.values() if type(value) is dict else value):
                yield from reference_bytes(item)


def exclusion_windows(path):
    blocked, rows = set(), 0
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
            for raw in reference_bytes(value):
                blocked.update(grams(raw))
        rows += 1
    if not rows:
        raise ValueError("empty LiveBench exclusion file")
    return blocked, rows


def pack_record(row, fields):
    prompt_field, think_field, answer_field = fields
    prompt, work, answer = (row.get(name) for name in fields)
    if type(prompt) is not str or not prompt.strip():
        raise ValueError(f"distillation row requires a nonempty {prompt_field} string")
    if type(answer) not in (str, int) or not str(answer).strip():
        raise ValueError(f"distillation row requires a nonempty {answer_field} string or integer")
    if work is None:
        work = ""
    if type(work) is not str:
        raise ValueError(f"distillation field {think_field} must be text or null")
    work = work.strip()
    if work.startswith("<think>") and work.endswith("</think>"):
        work = work[len("<think>"):-len("</think>")].strip()
    if "<think>" in work or "</think>" in work:
        raise ValueError("distillation reasoning contains an embedded or incomplete think block")
    reasoning = f"<think>{work}</think>\n" if work else ""
    return (prompt.rstrip("\r\n") + "\n" + reasoning + str(answer).rstrip("\r\n") + "\n\n").encode()


def split_documents(documents, *, cap, blocked, seed):
    rng = random.Random(seed)
    rng.shuffle(documents)
    target = max(1, min(sum(map(len, documents)), cap) // 5)
    # Try a few deterministic holdouts when shared boilerplate starves one side.
    for attempt in range(min(len(documents), 16)):
        order = documents[attempt:] + documents[:attempt]
        held, remaining, held_windows = bytearray(), [], set()
        for doc in order:
            if len(held) >= target or len(held) + len(doc) >= cap:
                remaining.append(doc)
                continue
            boundary = bytes(held[-(GRAM_BYTES - 1):]) + doc
            if any(gram in blocked for gram in grams(boundary)):
                remaining.append(doc)
                continue
            held.extend(doc)
            held_windows.update(grams(boundary))
        if not held:
            continue
        train, train_rows = train_documents(remaining, cap-len(held), blocked | held_windows)
        if train:
            return train, bytes(held), train_rows, len(documents)-len(remaining)
    raise ValueError("could not form two nonempty disjoint streams within the size cap")


def prepare(directory, *, input_jsonl=None, hf_dataset=None, prompt_field="prompt", think_field="reasoning",
            answer_field="answer", exclude_jsonl=None, size_bytes=3_000_000, seed=42):
    if (input_jsonl is None) == (hf_dataset is None):
        raise ValueError("choose exactly one distillation source")
    if type(size_bytes) is not int or size_bytes < 2:
        raise ValueError("size cap must allow two streams")
    local = Path(input_jsonl) if input_jsonl is not None else None
    excluded = Path(exclude_jsonl) if exclude_jsonl is not None else None
    excluded_sha = digest(excluded) if excluded is not None else None
    blocked, excluded_rows = exclusion_windows(excluded) if excluded is not None else (set(), 0)
    fields = (prompt_field, think_field, answer_field)
    source = iter_jsonl(local) if local is not None else hub_rows(hf_dataset)
    local_sha = digest(local) if local is not None else None
    documents, seen = [], set()
    count = contaminated = oversized = duplicate = received = 0
    with closing(source) as rows:
        for row in rows:
            count += 1
            raw = pack_record(row, fields)
            if len(raw) >= size_bytes:
                oversized += 1
            elif any(gram in blocked for gram in grams(raw)):
                contaminated += 1
            elif (key := hashlib.sha256(raw).digest()) in seen:
                duplicate += 1
            else:
                seen.add(key)
                documents.append(raw)
                received += len(raw)
            if received >= 3 * size_bytes or (local is None and count >= MAX_HUB_ROWS):
                break
    train, held, train_rows, held_rows = split_documents(documents, cap=size_bytes, blocked=blocked, seed=seed)
    assert_disjoint((train,), {"distillation eval": held})
    if any(gram in blocked for raw in (train, held) for gram in grams(raw)):
        raise ValueError("distillation streams overlap the LiveBench exclusion")
    if ((local is not None and digest(local) != local_sha)
            or (excluded is not None and digest(excluded) != excluded_sha)):
        raise ValueError("distillation input changed during packing")
    payloads = {"stream-train.bin": train, "stream-eval.bin": held}
    files = {name: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), records=n)
             for (name, raw), n in zip(payloads.items(), (train_rows, held_rows), strict=True)}
    overlap = {"train_eval": 0}
    if excluded is not None:
        overlap.update(train_excluded=0, eval_excluded=0)
    manifest = dict(schema="nexus-distill-corpus-v1", seed=seed, size_cap_bytes=size_bytes, files=files,
                    source=dict(sha256=local_sha, hub=hf_dataset, rows_scanned=count),
                    exclusion=None if excluded is None else dict(sha256=excluded_sha, rows=excluded_rows),
                    fields=dict(zip(("prompt", "think", "answer"), fields, strict=True)),
                    rejected=dict(contaminated=contaminated, oversized=oversized, duplicate=duplicate,
                                  unselected=len(documents)-train_rows-held_rows),
                    shared_32_byte_windows=overlap, donor_forward_calls=0)
    publish_bundle(Path(directory), payloads, "distill_manifest.json", manifest)
    return manifest


def size_cap(text):
    try:
        cap = int(Decimal(text) * 1_000_000)
        if cap < 2:
            raise ValueError
        return cap
    except (InvalidOperation, ValueError, OverflowError):
        raise argparse.ArgumentTypeError("expected a finite positive megabyte cap") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-jsonl", type=Path)
    source.add_argument("--hf-dataset")
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument("--think-field", default="reasoning")
    parser.add_argument("--answer-field", default="answer")
    parser.add_argument("--exclude-jsonl", type=Path)
    parser.add_argument("--size-mb", type=size_cap, default=3_000_000, dest="size_bytes")
    parser.add_argument("--seed", type=int, default=42)
    args = vars(parser.parse_args(argv))
    try:
        manifest = prepare(args.pop("out_dir"), **args)
    except (ValueError, OSError, RuntimeError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, allow_nan=False))


if __name__ == "__main__":
    main()
