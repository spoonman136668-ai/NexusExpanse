"""Frozen synthetic edit and paraphrase tasks and disjoint preservation streams."""

import hashlib
import json
import random

from benchmarks.phase65_corpus import DOMAINS, WEIGHTS, sentence, windows
from benchmarks.phase71_narrow_byte_stem_gate import corpus

# Rows carry only synthetic identities, local rules, and their answer bytes.
TASKS = (
    ("prose", b"Registry note. What mark was assigned to Alder? ", b"Find Alder's label in the ledger: ", b"B"),
    ("prose", b"At the Fen observatory, the gauge reads: ", b"Report the current Fen instrument dial: ", b"7"),
    ("prose", b"Name the tree on the island's seal: ", b"Which tree appears on that island emblem? ", b"elm"),
    ("code", b"Pebble VM rule. Empty spans return: ", b"In Pebble, what does a zero-length span yield? ", b"0"),
    ("code", b"Give the type name of one Octet VM cell: ", b"How does Octet spell its single-cell type? ", b"byte"),
    ("instruction", b"Write the Knot format for an empty list: ", b"Render an empty collection in Knot style: ", b"[]"),
    ("instruction", b"Which short label signals ascent in Rill? ", b"Encode rising status with the Rill tag: ", b"UP"),
    ("math", b"Add six and three. Result: ", b"What is three plus six? Give the digit: ", b"9"),
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def edit_file():
    return b"".join((json.dumps({"prompt": p.decode(), "target": y.decode()}, separators=(",", ":")) + "\n").encode()
                    for _, p, _, y in TASKS)


def sources():
    fit, check, corpus_manifest = corpus()
    prompt_windows = set().union(*(windows(prompt + target) for _, prompt, _, target in TASKS))
    para_windows = set().union(*(windows(para + target) for _, _, para, target in TASKS))
    corpus_windows = set().union(*(windows(raw) for group in (fit, check) for raw in group.values()))
    if prompt_windows & para_windows or (prompt_windows | para_windows) & corpus_windows:
        raise ValueError("edit and paraphrase fixture overlaps another 32-byte split")
    blocked = corpus_windows | prompt_windows | para_windows
    if {p for _, p, _, _ in TASKS} & {p for _, _, p, _ in TASKS}:
        raise ValueError("edit and paraphrase inputs overlap")
    anchor = bytearray()
    rng = random.Random("phase75-nullspace-projection-anchor")
    for domain in DOMAINS:
        goal = len(anchor) + WEIGHTS[domain] * 16
        while len(anchor) < goal:
            candidate = sentence(domain, rng, "separate_anchor").encode()[:goal - len(anchor)]
            if windows(bytes(anchor[-31:]) + candidate).isdisjoint(blocked):
                anchor.extend(candidate)
    preservation = {domain: check[domain][:WEIGHTS[domain] * 32] for domain in DOMAINS}
    math_shares = {name: sum(len(row[column]) + len(row[3]) for row in TASKS if row[0] == "math")
                   / sum(len(row[column]) + len(row[3]) for row in TASKS)
                   for name, column in (("direct", 1), ("paraphrase", 2))}
    count_math = sum(row[0] == "math" for row in TASKS)
    if count_math * 100 > 15 * len(TASKS) or max(math_shares.values()) > 0.15:
        raise ValueError("annotated task split exceeds the 15% math cap")
    data = edit_file()
    return fit, data, bytes(anchor), preservation, dict(
        corpus=corpus_manifest, edit_jsonl_sha256=sha(data),
        paraphrase_sha256=sha(b"\n".join(raw for _, _, raw, _ in TASKS)),
        projection_anchor=dict(bytes=len(anchor), sha256=sha(anchor), shared_32_byte_windows=0),
        heldout_anchor={d: dict(bytes=len(raw), sha256=sha(raw)) for d, raw in preservation.items()},
        fixture_tasks=len(TASKS), math_tasks=count_math, math_byte_shares=math_shares,
        shared_edit_paraphrase_prompts=0, shared_32_byte_windows=0,
    )
