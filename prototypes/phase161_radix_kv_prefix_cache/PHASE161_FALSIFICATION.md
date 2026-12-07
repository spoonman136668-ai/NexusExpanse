# Phase 161 — preregistered standalone falsification protocol

Scope: DEV prototype only. No Nexus runtime imports, training, donor, deployment,
weight writes, tokenizer, or changes to the existing model/KV architecture.

## Contract and assumptions

- Immutable causal model snapshot in eval mode. Namespace binds weights, model
  revision, dtype/device, absolute position convention, masks/window, all
  conditioning and tenant. Invalidate on any change. Caller is trusted to
  publish only valid causal KV; no authentication across untrusted processes.
- Chained SHA-256 of full 64/128-byte edges; compare raw edges and parents on hits.
  Prefix search is O(number of blocks), descriptor attachment O(1). Standard
  dense PyTorch attention requires private contiguous KV materialization O(KV
  bytes), included in timing. No claim of O(1) mutable tensor cloning. A paged
  attention backend would be a separate integration. Exact aligned hits replay
  one byte to recover next-byte logits, without storing logits in cache.
- Global block LRU with deterministic deepest-first recency ties. The parent
  is always touched along with a descendant and is made newer than it, so
  normal eviction preserves reachable ancestors. Lookup fails closed if any
  link is absent. Oversized prompts admit the longest root prefix that fits.
- Strict cap on cache-owned actual tensor storage, not process RSS, Python
  metadata, allocator reservation, in-flight request buffers or GPU workspace.
  Entries each require a positive block payload; metadata count is bounded by
  max_bytes / block_payload. Returned request KV is private. Handles do not pin
  evicted memory; stale handles raise KeyError. Lookup/materialize atomic inside
  prefill; concurrent model execution safety remains the caller's responsibility.
- Only append-only full causal per-byte KV with sequence axis -2. Compressed,
  boundary-selective, sliding-window, quantized or stateful Nexus caches require
  an explicit adapter and independent native qualification. No cross-tenant reuse.

## Frozen standalone gates (before first scored run)

Seeds 11, 23, 37, 53, 71. CPU float32, one intra-op thread, deterministic
model initialization, eval/no_grad, raw bytes. Two-layer toy causal self-attention
(width 32, 4 heads) with dense masked attention, no trained checkpoint. Identical
weights, requests and model forward for fresh and cached arms. Same byte prompts
per arm; repeated prefix from deterministic UTF-8 code/prose/chat text, 2048 bytes;
8 sequential requests per workload. Multi-turn appends 16 bytes per turn; Best-of-N
uses same 2048-byte prompt plus independent 16-byte suffixes. Cache starts cold on
each measured workload; include first prefill, hashing, copies, publication,
lookup, and all eight next-byte logit computations. No batch-kernel advantage
claimed: compare identical sequential serving schedule. Warm up both arms outside
measurement, three paired trials per seed/workload, alternate ordering, median
of paired speedup ratios. No warm-hit-only gate or exclusion of slow seeds.

PASS requires **each of 5 seeds, each of 2 workloads** >= 3.0x aggregate TTFT
speedup (sum of eight per-request TTFTs) AND maximum absolute next-byte logit
error <= 1e-5, finite results, identical raw input, bounded cache-owned RAM
(16 MiB). Also report warm-request median TTFT and cold amortized ratios.
No timing threshold relaxation. If speed fails, record failure, do not publish
as a passed phase. No retries selected by outcome. Timings are hardware-specific.

Correctness: flag-off exact fresh parity, cache miss, partial/exact/multi-turn/
8-way fork parity, 64/128 blocks, zero added params, exact unchanged weights,
100 fixed-length future-perturbation probes with 0.0 prefix-logit discrepancy,
independent caller/producer mutation isolation, namespace/layout rejection,
LRU/cap/oversized entries/stale handles, and zero donor calls by construction.
Check cached-versus-fresh next-byte logits separately (<=1e-5 FP32). No inference
quality, scientific learning, fw128, INT8, GPU, or deployment pass implied.

Run from the folder: `python -m pytest -q -s` (PyTorch and pytest preinstalled).
Standalone correctness can be run with `python -m pytest -q -k 'not benchmark'`.
The full command includes the performance gate. Native qualification must freeze
model/snapshot SHA, corpus hashes, position/KV adapter, exact CPU/GPU environment,
matched batched and sequential controls, and all Nexus AGENTS.md regression gates
before using production weights. No native run or promotion authorized here.

## Local standalone evidence — 2026-12-07

ENGINEERING: **PASS (standalone Linux CPU only)**. SCIENTIFIC: **UNVERIFIED**.
DEPLOYMENT: **NOT RUN**. No native Nexus model or checkpoint was evaluated.

Repository branch observed before implementation: `2db4254cc36dea52e113f06b8da04985fe973e03`.
Latest branch inspected after standalone tests: `0bdacfcfe211d5a04087eabe53754550808a93d0`.
These identify repository context, not the tested prototype source. Tested source
SHA-256 fingerprints follow. Local protocol was drafted before scoring, not
committed in advance; these are development measurements, not native qualification.

- Linux x86_64, PyTorch 2.10.0+cpu, pytest 9.0.2, one intra-op thread.
- Initial eight correctness cases passed. Two monolithic benchmark attempts were
  interrupted by execution timeout after nine rows each; neither was counted as a
  complete pass. Exact independent cached-prefix causality was added before the
  final run. Benchmark cases were parameterized for disjoint execution; an
  intermediate collection error was corrected before final execution. No workload,
  seed, trial count, threshold, model, or timing method was changed to obtain a pass.
- Final exhaustive partition: `python -m pytest -q -s -k 'not best_of_8'`
  (13 passed, 5 deselected, 19.02 s); `python -m pytest -q -s -k best_of_8`
  (5 passed, 13 deselected, 17.50 s). Union: all 18 collected cases, zero failures.
- All ten final speedup gates passed; all next-byte logits matched exactly (0.0
  maximum absolute error), and 100 future-perturbation probes passed exactly.
- Cache-owned KV peak: 1,114,112 bytes (multi-turn), 1,048,576 bytes (Best-of-8),
  both below 16 MiB. This is not total process RAM. No model weight changed;
  zero added trainable parameters and no donor execution in the toy harness.
- Fresh vs cached forwarded bytes: 16,960 vs 2,368 (multi-turn), 16,512 vs
  2,176 (Best-of-8). Cold request included; warm medians are not the gate.

| Seed | Workload | Fresh total ms | Cached total ms | Speedup | Warm cached ms | Max error |
|---:|---|---:|---:|---:|---:|---:|
| 11 | multi_turn | 762.722 | 102.588 | 7.440x | 2.417 | 0.0 |
| 23 | multi_turn | 779.504 | 109.542 | 7.116x | 2.483 | 0.0 |
| 37 | multi_turn | 763.499 | 104.807 | 7.116x | 2.414 | 0.0 |
| 53 | multi_turn | 754.372 | 105.940 | 7.121x | 2.502 | 0.0 |
| 71 | multi_turn | 788.660 | 114.293 | 6.900x | 2.585 | 0.0 |
| 11 | best_of_8 | 699.215 | 96.580 | 7.328x | 1.095 | 0.0 |
| 23 | best_of_8 | 718.089 | 96.874 | 7.413x | 1.303 | 0.0 |
| 37 | best_of_8 | 743.136 | 99.975 | 7.237x | 1.316 | 0.0 |
| 53 | best_of_8 | 724.833 | 102.351 | 7.090x | 1.218 | 0.0 |
| 71 | best_of_8 | 694.537 | 95.675 | 7.259x | 1.139 | 0.0 |

Source SHA-256 (final tested code):

- `radix_kv_prefix_cache.py`: `6b1f1d60adff49ac40540226ecbe7158d6f96e96fb7700af7fb899e722c872ca`
- `test_radix_kv_prefix_cache.py`: `34b63a23f06d9c5722a9d131f03fd16d85891e03a01ebdf2be75d7648f8460f8`

Final shard stdout SHA-256:

- `phase161_shard_a.txt`: `eb5a232e9ff07a180ef8d62d16fbc48ae3140afc36b6c84058de5d50b8369245`
- `phase161_shard_b.txt`: `27528faaf9d774bea019f2c863d61589b76fed3ba2632cc31fdf8e0817d3bdc4`

Native integration, Windows/GPU/INT8, Nexus full regression and real batched
serving remain unverified. No speed or learning claim for the deployed model.
