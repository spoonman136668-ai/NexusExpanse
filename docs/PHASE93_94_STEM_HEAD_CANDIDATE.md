# Phase 93/94 candidate — qualification HOLD

Base: f2be574d721b4e677d3d2fe2eeaa585c3e0ef032. Isolated branch only.
The 768→256 draft head has 196,864 parameters; the 4→16→1 brake has
97. Calibration buffers are additional non-KV state. Existing native
INT8 codec is used by optional config/state keys. The base constructor
and snapshot format remain unchanged when the head is absent.

Reference mode reuses native scalar lower/upper cache kernels, including
rolling eviction and transactional rejection rollback. The explicitly
experimental --stem-parallel-verify path batches compact boundary queries
before rollover, falls back to scalar verification after rollover, and
is greedy-only. Different floating-point kernel geometries mean exact
target parity is not established for that path. Temporary rollback
workspace is not zero even though no persistent extra KV allocation is
intended. Neural-only fresh-cursor generation is supported; adaptive,
episodic, repetition and Engram mixing are intentionally rejected. Brake
hook signals abstain/retrieve rather than invoking any external system.

## Local developer checks (not yet executed)
```sh
python -m pytest -q tests/test_phase93_94_stem_spec_brake.py
python -m pytest -q
python benchmarks/prefix_causality_dev.py
```

## Local RTX runner, preliminary single-seed measurement
```sh
python scripts/qualify_phase93_94_gpu.py --snapshot ../nexus_out/base.pt --snapshot-sha256 YOUR_SHA256 --train-file ../nexus_out/train.bin --calibration-file ../nexus_out/cal.bin --eval-file ../nexus_out/eval.bin --fw128 ../nexus_out/fw128.bin --corpus-manifest ../nexus_out/stem-manifest.json --excluded-pack ../nexus_out/eval_ladder_pack.jsonl --excluded-pack ../nexus_out/livebench_official.jsonl --export ../nexus_out/stem-int8.pt --out ../nexus_out/phase93-94-local.json
```
The manifest must contain training_sha256 (selected prefix), source_sha256
(full training file), and domain_bytes with integer keys prose, code,
instruction, math, safety summing to the selected training byte count.
These are caller-supplied accounting, not independent domain classification.
Use separate SHA-pinned streams; no shared 32-byte windows between
selected prefixes. The script measures selected-prefix anchor drift,
not canonical full fw128 qualification unless the full anchor is
included. Five-minute fit is a wall-time budget; evaluation and
serialization take additional time. Add --parallel for the experimental
greedy measurement. No threshold changes after scored runs. Before
scientific qualification, preregister five seeds, complete 5-pillar
corpus/anchor/exclusion provenance, math-byte share and all promotion
criteria in AGENTS.md. No release promotion or merge authorized.

Candidate is not CPU- or GPU-qualified. The full repository could not
be cloned in the authoring environment (DNS blocked). No test count,
greedy parity, measured BPB, speedup, AUROC, or deployment success may
be asserted from this commit alone.
