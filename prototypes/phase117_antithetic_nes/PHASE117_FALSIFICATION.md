# Phase 117 — Antithetic subspace NES

**ENGINEERING: PASS (standalone CPU only). SCIENTIFIC: UNVERIFIED. DEPLOYMENT: NOT RUN.**

## Algorithm and scope

For isotropic Gaussian noise on k selected coordinates, the fixed-variance Gaussian natural-gradient direction is proportional to the ordinary smoothed-reward gradient; absorb the variance factor into the learning rate. With P seed pairs, the raw estimator is `sum((R+ - R-)*z)/(2*P*sigma)`. Signed midranks and centered z-score are optional biased fitness shaping, not the raw estimator. P=1 with raw differences is the two-point MeZO-style reward maximizer. Flat/tied rewards can yield zero signal; no surrogate gradient is used. No low-rank factorization is implemented: select existing contiguous FP32/FP64 weight coordinates. Do not perturb live inference weights concurrently, mutate model state in callbacks, or train packed INT8 weights directly. Eval-mode and absent gradients are required. Rewards must be deterministic fractions of discrete verifier passes; use identical task batches and decoding conditions for each +/- pair.

Seed replay avoids storing a population of tensors. Persistent storage consists of selected-coordinate indices, PRNG state, configuration and a warm-start scalar anchor. Transient storage includes O(k) selected-coordinate snapshots, candidate and noise tensors, plus O(P) scalar records; no claim of constant memory in k or P, no persistent optimizer or gradient buffers. CPU-generated noise is replayable within a fixed PyTorch version/device/dtype configuration. A snapshot is necessary for exact restoration; floating-point add/subtract alone is insufficient. The proposed candidate is evaluated against the original anchor, never a moving baseline. Failed or nonfinite anchors restore selected weights. Exceptions restore the seed stream as well. Rejected-step metrics describe the rejected candidate, not the restored model. This is not a transactional guard for arbitrary callback side effects. Native quantized inference, CUDA VRAM and concurrent operation are untested.

## Standalone CPU receipt (not a qualification run)

PyTorch 2.10.0+cpu, pytest 9.0.2, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1. Run from this directory: `python -m pytest -q -s -p no:cacheprovider`. Final suite: 15 passed in 1.47 s. 100 exact prefix probes, exact weight restoration, no backward/autograd/grad buffers, unchanged inference parameter identity, no cache in the synthetic model, synthetic BPB rollback and reference INT8 pack/save/load/unpack/repack parity. Native Nexus codec and actual fw128 are not tested. No donor used. The synthetic task has no math corpus, but generalist math byte share is unmeasured.

The fixed CPU smoke uses one-byte argmax exact matches on eight inputs, a 256-way output, 64 selected coordinates, identical initialization (12.5%), sigma=.25, lr=.1, raw fitness and 120 reward calls per arm per seed (plus initial/final evaluation). NES P=7, eight updates; MeZO and greedy antithetic random search each 40 updates. Anchor calls differ (8 vs 40); constant anchor isolates optimizer behavior, with a separate actual synthetic BPB negative control. This is train-set fit, not held-out transfer or equal wall/anchor compute.

| Seed | NES | MeZO | Random | NES s | MeZO s | Random s |
|---|---:|---:|---:|---:|---:|---:|
| 0 | .500 | .875 | .750 | .0104 | .0142 | .0121 |
| 1 | .750 | .750 | .625 | .0110 | .0120 | .0116 |
| 2 | .625 | .625 | .500 | .0131 | .0125 | .0128 |
| 3 | .750 | .750 | .625 | .0107 | .0139 | .0129 |
| 4 | .875 | .875 | .750 | .0110 | .0205 | .0143 |
| Mean | .700 | .775 | .650 | .01124 | .01462 | .01274 |

Negative result: NES loses to MeZO by 7.5 percentage points; wins zero seeds, ties four, loses one. No superiority claim. Timing is a tiny CPU smoke, not a GPU speed claim. No SFT arm was run.

## Proposed full-scale preregistration (NOT EXECUTED)

Before scored compute, owner approves and freezes candidate Git SHA/tree, native warm-start checkpoint and codec SHA-256, five seeds 0–4, exact UTF-8 corpus manifests, split assignments, prompt/decoding/verifier policy, hardware and versions, fw128/fw192 baseline, hyperparameters and budgets. Do not tune on held-out or anchor results. No shared 32-byte windows between train/eval/anchor and excluded benchmark packs. Measure actual UTF-8 training bytes, cap math/formal verification at 15%; refuse dispatch if missing or above cap. Preserve every seed and rejected update in immutable receipts. No paid APIs or donors.

Arms: fully trained matched-start SFT/backprop proxy (same selected weights, supervised targets available equally to all), two-point MeZO, P=7 NES, greedy antithetic random search, frozen no-update control. Use common deterministic verifier and identical train/eval items. SFT uses CE only for its own arm; score all arms with discrete held-out pass@1. Match verifier calls for forward-only arms including candidate evaluation; report anchor calls separately. Also run an equal wall-clock/compute budget comparison including forward, backward, verifier, anchor and transfer costs. Fix target exposure and search/tuning budgets; no SFT reference advantage. Report raw vs shaped NES as a preregistered ablation, no post-result switching. Separate negative control with shuffled reward and a zero-signal verifier. Log pair nonzero rates and rollback counts.

Proposed promotion thresholds: NES mean held-out pass@1 at least +5 percentage points over strongest trained control, positive paired gain in all five seeds, replicated independently on a second frozen holdout. Require at least 1.5x lower peak total CUDA allocated memory than SFT and peak reserved plus process GPU memory reported; target ~600 MiB total process usage is UNVERIFIED and must be measured. Reset CUDA peak counters after warmup, synchronize wall timers, include the full adaptation/verification/rollback path, report elapsed seconds and total forward calls. Require fw128 <= warm-start +0.01 BPB at every accepted step and after native INT8 export/reload, zero donor calls, zero extra inference params/KV, native bit-exact INT8 replay, exact 0.0 prefix drift over 100 native probes, full regression and five-pillar independent evaluation (world/prose, multilingual code, non-math instruction, bounded math, calibration/abstention/Harbor-Bridge safety). Fail on any protected domain regression under repository contract. Stop on nonfinite state, leakage, budget exhaustion or invariant failure; no checkpoint promotion without independent qualification and owner acceptance. A negative or tied result is preserved; do not move thresholds.
