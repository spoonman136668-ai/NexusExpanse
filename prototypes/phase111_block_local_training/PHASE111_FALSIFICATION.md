# Phase 111 — standalone-only / SCIENTIFIC UNVERIFIED

## Frozen standalone smoke protocol (before local execution)
CPU FP32, 1 thread, 16 layers, width 32, 4 heads, context 32, batch 4.
Five seeds 11, 22, 33, 44, 55; 24 updates/arm, AdamW lr 0.002.
Identical initial backbone, exact same train windows/order and held-out windows,
identical update count per backbone parameter. Extra local-head compute is counted
in elapsed time, not hidden. Synthetic ASCII narrative lines, disjoint train/held-out
32-byte substrings, 0 math bytes. Not a generalist corpus or scored qualification.
BPB = cross entropy / ln(2), final native head only; report every seed and mean
paired gap (local minus global), no pass threshold for this short smoke. The pytest
assertion checks finite metrics and completion, not model quality. Do not tune on it.
Saved-storage gate >=2x global/local, same input, same backbone weights, including
local head activations, excluding persistent parameters/buffers. This is not VRAM.

## Full qualification (proposed; must be committed before scored compute)
- Freeze accepted baseline SHA/tree and checkpoint, native 4L+12L boundary routing,
  optimizer, schedule, dtype, context, batch, corpus hashes, holdouts, seeds,
  actual UTF-8 byte weights, stop budget and hardware/software manifests.
- Arms: global backprop vs 4-block local immediate updates; add global checkpointing
  as a strong memory control. Same starting checkpoint/data/actions/token-free byte
  budget; report compute and matched wall-time sensitivity separately.
- Five paired seeds, same 11/22/33/44/55; no selective restart or post-result tuning.
- Proposed gates: >=2x lower peak live saved storage AND peak activation-attributable
  CUDA memory; report total max allocated/reserved and baseline persistent bytes.
  Measure fresh processes, synchronized warmups and steady-state wall speed, target
  no slowdown (local/global throughput >=1.0). Held-out BPB gap <=+0.01 for each seed
  and no regression in independent prose/code/non-math instruction BPB; fw128 drift
  <=+0.01 vs warm-start anchor for every seed; math_share <=15% by actual raw bytes.
  Report fw192, all five AGENTS.md pillars, calibration/abstention/Harbor-Bridge,
  and per-language code plus non-math constraints, not aggregate BPB alone.
- Verify zero train/eval/excluded benchmark shared 32-byte windows; freeze manifests.
  Run full offline regression and 100 native prefix probes, exact INT8 replay,
  flag-off parity, zero donor calls, and no new inference parameters or KV bytes.
- Verify inference speed using paired identical exported weights and execution path;
  1.00x is structural, measured timings have variance. Confirm native cache parity.
- Fail on any gate, preserve all negatives, no promotion. Independent reproduction
  and owner acceptance required. Full qualification has NOT been dispatched.

## Limitations
Training changes representations: detach eliminates cross-block credit assignment;
local heads may incentivize shallow predictors and harm deeper reasoning. Later
blocks consume representations from before the preceding block's optimizer update.
Training-only heads/optimizer states cost memory; total VRAM reduction need not equal
saved activation reduction. Fixed padding ensures equal CPU arithmetic shape but is
not a speed optimization. No production tokenizer, cache, codec or routing exercised.

## Observed standalone receipt (CPU torch 2.10.0, pytest 9.0.2)
8 passed in 10.83s. Global saved peak 5,442,564 bytes; local 1,485,828 bytes;
3.662984x reduction. Exact prefix discrepancy 0 across 200 probes; gradient
isolation, flag-off, reference INT8 round-trip and meter lifetime tests passed.
Train SHA-256 4558a04ff794df8a74e1722980f630fb370575f03cbaa82b530888f61810e211;
held-out SHA-256 5088f527363c397872aa29695f13d718cba479078306c43f1a886d2a9ae56a0f.
No shared 32-byte windows within these two synthetic streams. External benchmark
exclusion not checked. Math bytes 0 by construction; no math capability measured.

| Seed | Global BPB | Local BPB | Local-global | Global seconds | Local seconds |
|---|---:|---:|---:|---:|---:|
| 11 | 5.753732 | 5.701466 | -0.052266 | 0.4738 | 0.5568 |
| 22 | 5.309348 | 5.285433 | -0.023916 | 0.4874 | 0.6543 |
| 33 | 5.451070 | 5.467491 | +0.016421 | 0.4906 | 0.5616 |
| 44 | 5.607247 | 5.553806 | -0.053441 | 0.4795 | 0.6260 |
| 55 | 5.599420 | 5.471529 | -0.127892 | 0.4869 | 0.5624 |

Mean paired gap -0.048219 BPB; seed 33 violates the proposed +0.01 tolerance.
Local summed wall time ~1.22x global (timing exploratory, no synchronized GPU).
ENGINEERING: standalone PASS. SCIENTIFIC: UNVERIFIED, mixed smoke results.
DEPLOYMENT: NOT AUTHORIZED / NOT PERFORMED. CUDA VRAM, native fw128/fw192,
production speed/cache/codec, full repository regression and all five pillars
remain unverified. No production or scientific promotion claimed.
