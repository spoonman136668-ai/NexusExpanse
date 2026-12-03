"""Deterministic offline corpus for the Phase 63 development comparison."""

import hashlib
import random

DOMAINS = ("prose", "code", "instruction", "math")
WEIGHTS = dict(zip(DOMAINS, (40, 25, 20, 15), strict=True))
NOUNS = ("cedar", "orchid", "harbor", "glacier", "marsh", "quartz", "spruce", "ocean")
VERBS = ("shades", "shelters", "follows", "crosses", "covers", "marks", "hides", "joins")


def sentence(domain, rng, split):
    nouns = NOUNS if split == "fit" else ("maple", "canyon", "grove", "bay", "meadow", "basalt", "cliff", "lagoon")
    x, y, z = rng.sample(nouns, 3)
    verb = rng.choice(VERBS)
    a, b = rng.sample(range(10, 100), 2)
    if domain == "prose":
        return f"The {x} {verb} the {y} near the {z}. Site {a} recorded {b} sightings.\n"
    if domain == "code":
        return rng.choice((
            f"def {x}_{a}({y}):\n    return {y} + {b}  # {z}\n",
            f"const {x}_{a} = ({y}) => {y} * {b}; // {z}\n",
            f"fn {x}_{a}({y}: i32) -> i32 {{ {y} - {b} }} // {z}\n",
        ))
    if domain == "instruction":
        return f"Label {a}: put {x} before {y}, omit {z}.\nAnswer {b}: {x}, {y}.\n"
    return f"Exercise {x}_{a}: {a} + {b} = {a+b}; {b} * {a} = {a*b}.\n"


def windows(data):
    return {data[i:i + 32] for i in range(len(data) - 31)}


def build():
    blocked = set()
    splits = {}
    for split, scale in (("fit", 1024), ("check", 192)):
        rng = random.Random(f"phase63-byte-corpus:{split}")
        group = {}
        for domain, weight in WEIGHTS.items():
            size = weight * scale
            data = bytearray()
            attempts = 0
            while len(data) < size:
                attempts += 1
                if attempts > 100_000:
                    raise ValueError((split, domain, len(data), size))
                candidate = sentence(domain, rng, split).encode("utf-8")[:size - len(data)]
                if windows(bytes(data[-31:]) + candidate).isdisjoint(blocked):
                    data.extend(candidate)
            group[domain] = bytes(data)
        for data in group.values():
            blocked.update(windows(data))
        splits[split] = group
    check = splits["check"]
    train_windows = set().union(*(windows(raw) for raw in splits["fit"].values()))
    overlap = {domain: len(train_windows & windows(raw)) for domain, raw in check.items()}
    if any(overlap.values()):
        raise ValueError("held-out stream shares a 32-byte training window")
    manifest = {split: {domain: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
                        for domain, raw in group.items()} for split, group in splits.items()}
    return splits["fit"], check, dict(splits=manifest, shared_32_byte_windows=overlap)
