# Phase 144 — Hybrid causal byte stem: falsification protocol

**Standalone CPU reference; not an authorized production experiment.** Freeze this document, code, corpus manifests, baseline export and environment on an isolated candidate SHA before scored production execution. No deployment, promotion, or external model call is authorized here.

## Hypothesis and architecture
Replacing lower layers 1–3 with bounded additive gated outer-product memory while retaining layer 4 and all 12 upper attention layers should reduce persistent lower-stem cache at long context without material prediction or anchor loss. Reference: per-head rank r=D/H; identical QKV/output/FFN shapes, current-byte scalar gates, no added parameters. S_t=decay_t*S_(t-1)+write_t*k_t outer v_t; y_t=q_t@S_t. Bounded decay [0.80,0.99]; additive decay, not residual-error delta rule. Per recurrent layer O(H*r²) persistent state and per-byte work independent of sequence length. Whole model NOT O(1): layer 4 and upper attention still grow. Chunked differentiable scan is serial within chunks, not a fused parallel prefix kernel; training activations grow. Upper reference selects every fourth byte and carries latest completed boundary; not production Nexus routing.

Persistent lower cache bytes at batch B, width D, H heads, element size e, length N: baseline 8*B*e*N*D; hybrid B*e*(2*N*D+3*H*r²); reduction 0.75-3*r/(8*N). At N=1024 the 70% gate requires r<=136.53 for equal dtype. Actual dtype/rank may change result. Count persistent tensors, peak allocator/workspace, metadata and upper caches separately.

## Standalone smoke — frozen before execution
Run `python -m pytest -q -s prototypes/phase144_hybrid_ssm_byte_stem`. CPU FP32 one thread, seeds 149..153; width 16, two heads, four lower and one upper layer; identical initial weights, eight AdamW updates at 0.003, matched windows/order. Six procedural domains: prose/code/instruction/science/calibration/math; train/eval/anchor generation seeds 14410/14411/14412. Verify raw math byte share <=15% and zero exact shared 32-byte windows on raw records; scheduled 25-byte windows: 1 math / 11 total. Record corpus hashes, per-domain next-byte BPB and macro mean, synthetic anchor drift from each arm's initial weights. Latency: fixed 64-byte prefix, 16 incremental bytes, one warmup, median of three samples. Engineering gates: finite metrics, exact 100-probe prefix causality, <=1e-5 streaming parity, >=70% actual lower cache reduction at 1024, standalone flag-off bit parity and canonical INT8 repack/replay. Synthetic BPB and latency are descriptive, not pass criteria; synthetic anchor is NOT fw128. Full 12-layer upper integration tested separately. Tiny randomly initialized controls are not trained production checkpoints.

## Proposed production gate — NOT EXECUTED
Before compute, owner binds exact source SHA/tree, runner/device, actual production routing, trained baseline snapshot, SHA-256 manifests of train, six domain heldouts, fw128/fw192, excluded evaluation packs and harness. Verify exact zero shared 32-byte windows across streams including concatenation boundaries. Freeze seeds 144..148, optimizer/schedule, rank/dtype, sample IDs, byte budgets, and fixed wall-clock/device budgets before first use. Stop on leakage, math >15% actual repeated exposure, custody drift, nonfinite values, invalid baseline or missing controls. No post-result tuning. Compare exact attention control and hybrid initialized by documented deterministic transplant from same fully trained checkpoint; include ungated constant-decay ablation. Same data/order/optimizer, equal-byte/update comparison plus matched measured-compute comparison. No donor. Report every seed/domain, timing, compute, memory, parameters, uncertainty and failures. Fresh holdouts for any future repair.

| Metric | Proposed conjunctive gate |
|---|---|
| Causality | exactly 0.0 max absolute logit difference, 100 probes including boundaries on supported backends |
| Streaming | chunked vs incremental <=1e-5, same caches within tolerance |
| Lower cache | >=70% actual persistent reduction at 1024, 2048, 8192, 16384 bytes, real dtype, B=1 |
| Six-domain heldout BPB | hybrid minus control <=0.01 macro each seed; code/prose/instruction <=0.0 delta each seed; others <=0.01 each seed |
| Anchor | actual fw128 candidate minus warm-start <=+0.01 each of 5 seeds, fw192 and safety suites no regression |
| Decode | >=1.10x median speedup at 8K/16K each seed, same hardware/batch/bytes; p50/p95 |
| Other invariants | math <=15%, exact zero leakage, donor_forward_calls=0, production flag-off/INT8 bit parity, full regression |

Measure actual cache tensors after prefill, not projections; report total model and peak memory. Use fixed 256-byte continuation, >=5 repeats, alternate arm order, synchronize accelerator, reset independent caches. Full repo regression, real safety/calibration and syntax/instruction checks, independent reproduction and separate owner acceptance required. No scientific gain claim from engineering pass. Standalone INT8 weight format is canonical for reference only, not Nexus format and not lossless FP32.

### Pre-score negative retained
First full test attempt: 8 passed, 1 failed at exact 32-byte leakage check, before any optimization or heldout score. Fixed calibration template phrase was too long; shortened it to break the four shared windows across pairs of splits. No scored trials consumed. Re-run all tests with the same seed schedule and model controls; corpus hashes identify repaired fixtures.

Second attempt: fixed leakage check but the full process reached a 120-second execution limit before a complete seed receipt was captured. Execution of individual seeds is uncertain; do not treat those trials as completed or replay them. New smoke seeds 149..153, with same-length evaluation records batched by domain (no training or metric change), are registered here before running. Production seeds 144..148 remain a proposed independent production experiment, not authorized or executed.

## Final standalone receipt — 2026-12-07

ENGINEERING PASS: 9 passed in 23.35s, PyTorch 2.10.0+cpu / pytest 9.0.2, FP32 single thread. Nexus branch inspected at `06944ed6ab330d340318bd0657b32c0ce94ec8cd`, tree `a3c757f2a18b40e215fa6a54bb5faa6b6ced68e4`. Not CI or production acceptance.

- Exact prefix max=0.0 across 100 probes; both arms chunk/stream max=0.0.
- 1024-byte persistent lower tensors: attention 1,048,576 B; hybrid 265,216 B; reduction 74.70703125%.
- Flag-off and canonical INT8 repack/replay bit exact. All six domains finite; donor calls 0.
- Raw corpus math share 8.652482%; scheduled input math share 9.090909%; zero shared 32-byte windows across raw records in each split pair. Corpus SHA-256 (train, eval, anchor):
  - `2a77f288fb9572130d837ea1a41f5c11edcafd06384a44710f27b3e4dadfa7c1`
  - `eec8a1ec7bc8675bd5970522d04f1d94ef39af2d63ac09bea77078ad0759675b`
  - `8744074fec8b12dbea3aa922b7c722aa9e4d5170b403589b42036ee2d0377042`

| Seed | Attention BPB | Hybrid BPB | Delta | Attention ms/byte | Hybrid ms/byte |
|---|---:|---:|---:|---:|---:|
| 149 | 6.986406 | 7.109589 | +0.123183 | 0.733729 | 0.815447 |
| 150 | 7.290132 | 7.380313 | +0.090181 | 0.776476 | 0.899613 |
| 151 | 7.362980 | 7.419543 | +0.056563 | 0.764317 | 0.862810 |
| 152 | 7.458079 | 7.426786 | -0.031292 | 0.748624 | 0.833944 |
| 153 | 7.264590 | 7.316347 | +0.051757 | 0.746767 | 0.854438 |

| Domain | Mean attention BPB | Mean hybrid BPB | Delta |
|---|---:|---:|---:|
| calibration | 7.269159 | 7.324453 | +0.055294 |
| code | 7.272657 | 7.349638 | +0.076981 |
| instruction | 7.225634 | 7.297958 | +0.072325 |
| math | 7.331807 | 7.374137 | +0.042330 |
| prose | 7.254322 | 7.309677 | +0.055355 |
| science | 7.281045 | 7.327231 | +0.046186 |

All five seed/domain receipts (BPB deltas, hybrid minus attention; positive is worse):

| Seed | Prose | Code | Instruction | Science | Calibration | Math |
|---|---:|---:|---:|---:|---:|---:|
| 149 | +0.127276 | +0.111320 | +0.150335 | +0.139510 | +0.121076 | +0.089583 |
| 150 | +0.096566 | +0.107537 | +0.099705 | +0.080562 | +0.090768 | +0.065950 |
| 151 | +0.070765 | +0.058243 | +0.086134 | +0.007653 | +0.049537 | +0.067045 |
| 152 | -0.067704 | +0.019706 | -0.014450 | -0.034136 | -0.034598 | -0.056572 |
| 153 | +0.049874 | +0.088097 | +0.039898 | +0.037342 | +0.049688 | +0.045642 |

SCIENTIFIC SMOKE NEGATIVE: macro BPB 7.272437 -> 7.330516 (+0.058078); 4/5 seeds worse, all 6 mean domains worse. Mean CPU decode 0.753983 -> 0.853251 ms/byte (13.17% slower, 64-byte prefix). Mean training time 0.546388 -> 0.669465 s; synthetic anchor change -1.020234 vs -0.974769 BPB, not fw128. No production scientific gain verified.

Projected equal-dtype FP32 lower cache at width 32, heads 4 (not measured):

| Bytes of context | Attention tensor B | Hybrid tensor B | Reduction |
|---:|---:|---:|---:|
| 2048 | 2097152 | 527360 | 74.8535% |
| 8192 | 8388608 | 2100224 | 74.9634% |
| 16384 | 16777216 | 4197376 | 74.9817% |

DEPLOYMENT NOT AUTHORIZED; keep prototype isolated. No production fw128/fw192, CUDA/BF16, full repository regression, real heldouts or long-context timings verified. Next hypothesis: separately preregistered residual-error delta update or longer retention time scale against strongest matched control; no post-result tuning on these holdouts.

Tested source SHA-256:
- `hybrid_ssm_byte_stem.py`: `c00f3b46ba49804107c2cb433fe861a55b6bf8c11bf9f3f9249c422e1d3b2444`
- `test_hybrid_ssm_byte_stem.py`: `3159706f576ec32be94d9c1f065596cd94186f21060534fe29f4ddeb18b1af46`
