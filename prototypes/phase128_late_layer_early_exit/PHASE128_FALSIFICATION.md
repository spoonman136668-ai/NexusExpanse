# Phase 128 — shared-head confidence cascade

## Scope and cache contract

Standalone single-stream, 16-layer raw-byte decoder, CPU FP32 and dynamic INT8 linear compatibility. Layer 12 uses the same final norm and 256-output `lm_head` as layer 16. If confidence reaches the fixed threshold, the returned logits are the layer-12 logits. Every upper layer writes its own K/V projections from its own input norm applied to the unchanged layer-12 hidden state. Upper attention (Q, attention output) and FFN computation are skipped. The first skipped layer's K/V is exact relative to the same incoming history; subsequent skipped layers' K/V is generally approximate. Later full-depth steps attend to those approximate entries. No retroactive repair, no missing slots, no new persistent tensors, no second head, no donor. Cache capacity, dtype, shape and cursor are identical in both modes. Flag-off parity applies to fresh caches or identical histories, not a cache already altered by exits. Full-depth fallback is not exact recovery after an exit. 25% is the upper bound on skipped full block bodies, not on skipped FLOPs or latency. Upper K/V projection and extra head/softmax costs remain.

## Standalone diagnostic (not scientific qualification)

Five fixed seeds (11,23,37,53,71); thresholds 0.90, 0.95, 0.98, 0.99; 48 fixed pseudorandom raw bytes per seed, same inputs in both arms, one CPU thread, 3 alternating paired timed repetitions, median latency including cache allocation. Two fixtures: ordinary random weights and a deliberately overconfident negative control (head scaled by 32 before either arm, not during inference). No training or real checkpoint is used. Agreement is top-1 next-byte agreement on identical supplied histories, not ground-truth accuracy or free-running sequence identity. Report skipped block-body fraction, agreement, ms/byte and speedup for every seed. The diagnostic test validates metric collection, not attainment of scientific targets. No threshold selection from these results is allowed for qualification.

## Frozen proposed qualification gate (not executed)

Before any scored run, commit the harness and manifest: exact model/checkpoint/export SHA-256, native codec and runtime versions, GPU/driver, dataset and split hashes, fixed five seeds above, independent calibration and protected held-out sets, fixed prompts, generation lengths, timing settings, five-pillar metrics, and baseline fw128/fw192 BPB. Verify zero shared 32-byte windows and <=15% math training bytes if any training is introduced (none proposed). No donor or weight updates. Fixed primary arm tau=0.98, layer 12; other taus are diagnostic only. Compare identical frozen base, flag off vs on, both fresh per sequence; no retuning, no post-hoc threshold promotion. Include long contexts, mixed exit/fallback, no-exit and forced-exit negative controls. Report teacher-forced agreement and free-running task outcomes separately, per-domain and per-seed.

All five seeds must pass: >=1.15x paired median end-to-end decode speedup on target RTX 5070 Ti (warmup, GPU synchronization, matched length and batch=1); >=98% greedy byte agreement on matched prefixes (report exit-only agreement as well); zero degradation on every eval-ladder metric and all five repository pillars; exactly unchanged fw128 BPB for both the frozen flag-off weights and the enabled inference path; report fw192 as well. Require exact 0.0 prefix discrepancy on 100 native probes, zero added model parameters/cache payload bytes, exact frozen weight bytes, zero donor calls, native INT8 pack/reload parity and flag-off output parity. Run mandatory full repository regression and native build on exact candidate SHA before independent reproduction and separately authorized acceptance. Reject if any gate fails; if evidence missing, UNVERIFIED. No promotion based on standalone random models or test PASS. If approximate history causes regression, reject rather than masking it; exact replay/catch-up would be a different arm with measured overhead.

## Reproduce

From this directory: `python -m pytest -q -s` (PyTorch and pytest only). `python test_late_layer_early_exit.py` prints sweep JSON. PyTorch's built-in dynamic INT8 API is deprecated; its use here is a compatibility fixture, not evidence of native Nexus INT8 support.

## Observed CPU diagnostic result

PyTorch 2.10.0+cpu, pytest 9.0.2: 9 passed, 5 warnings, 41.80 seconds. Initial run: 8 passed, 1 failed (dynamic INT8 linear requires input dimension >=2); corrected linear inputs to singleton-batch tensors and reran all tests. Exact native Nexus qualification remains unverified. All values below are arithmetic means over the five seeds of per-seed metrics (latency is paired median ms/byte).

| Fixture | tau | skipped % | agreement % | baseline ms/byte | cascade ms/byte | speedup |
|---|---:|---:|---:|---:|---:|---:|
| random | .90 | 0 | 100 | 2.357 | 2.409 | .981 |
| random | .95 | 0 | 100 | 2.317 | 2.409 | .963 |
| random | .98 | 0 | 100 | 2.449 | 2.449 | 1.001 |
| random | .99 | 0 | 100 | 2.361 | 2.395 | .987 |
| overconfident | .90 | 16.667 | 75.000 | 2.450 | 2.196 | 1.120 |
| overconfident | .95 | 15.000 | 79.167 | 2.520 | 2.370 | 1.067 |
| overconfident | .98 | 12.604 | 82.917 | 2.515 | 2.266 | 1.116 |
| overconfident | .99 | 10.938 | 85.417 | 2.357 | 2.184 | 1.082 |

No threshold met both speed and agreement targets in either fixture. This is a negative diagnostic, not a trained-model falsification. ENGINEERING: standalone PASS. SCIENTIFIC: UNVERIFIED. DEPLOYMENT: not authorized or performed. No GPU, native eval-ladder, fw128/fw192, or full repository CI evidence.
