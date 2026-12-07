# Phase 119 — standalone falsification protocol

**ENGINEERING:** pending standalone tests. **SCIENTIFIC:** UNVERIFIED. **DEPLOYMENT:** not authorized.

Sources: Phase 113 `9200caecbdcc020280d8e3aab67eff62ec8337a8`, Phase 114 `aac221a1a9a2fa8c40b89707f2ff68d677194957`. Branch base inspected: `2bf3274a53ce132c22c960d0e28e9a88fcaf639f`.

## Frozen CPU diagnostic (before execution)

Seeds 11, 23, 37, 53, 71; synthetic ASCII three-byte examples with two context bytes and one scored continuation. Separate anchor fit/guard/test and adaptation fit/test rows; disjoint pairs within each domain. Anchor-only shared warm start: 100 AdamW steps, lr .02, width 16. Freeze embedding; adapt hidden and readout only. Four arms start from identical copies; 40 full-batch steps, MeZO eps .01/lr .03, hybrid K=5, ridge reg .01/anchor weight 4, target logit 8; ridge-only one solve (subsequent identical solves redundant); AdamW lr .01. All arms use the same guard cap +.01 on separate anchor guard, AdamW restores optimizer state on rejection. Timings include guard/rollback and ridge solve, exclude warm start and final evaluation. Record per-seed held-out conditional BPB, greedy one-byte exact match, independent held-out anchor drift, elapsed CPU wall time and accepted/rejected updates. Equal outer-step ceiling is not equal compute: disclose two MeZO objectives/step, extra ridge forward passes and one AdamW backward/step; ridge-only uses one fit. No seed selection or post-result tuning. Smoke tests test engineering, not superiority. Peak VRAM unavailable on CPU. This synthetic diagnostic is not a generalist corpus, native fw128 or protected benchmark. No native checkpoint use.

## Production qualification proposal (not executed)

Before scored GPU work, freeze candidate SHA/tree, exact warm checkpoint and native INT8 codec, real corpus manifests/splits, 5 paired seeds, upper subspace, learning rates chosen on a disjoint development set, K, ridge target definition, calibration/holdout splits, budgets, stops and environment. Use matched data/actions and two budgets (equal examples and equal wall-clock), report effective forward/backward counts, ridge passes, peak allocated and reserved CUDA VRAM, host FP64 Gram/snapshot bytes, end-to-end time, and discrete exact-match pass rate. Include frozen warm-start, AdamW, pure MeZO, ridge-only, hybrid and random-direction/anchor-off controls. Discrete pass/fail requires a separate prespecified arm; never use holdout reward for adaptation.

Proposed promotion threshold: hybrid paired mean BPB improvement >=0.05 over strongest non-backprop control and no more than 0.05 BPB worse than AdamW, >=4/5 seeds improve over strongest non-backprop control, no drop in discrete pass rate versus strongest control, >=2x lower peak allocated training VRAM than AdamW, every seed fw128 drift <=+0.01 (and report fw192), math/formal content <=15% of actual UTF-8 training bytes. Evaluate all five pillars independently, including code, prose and non-math instruction anti-drift, epistemic/abstention/firewall/Harbor-Bridge safety; reject any regression required by AGENTS.md. Verify zero shared 32-byte windows against all splits and excluded packs; freeze corpus hashes and byte counts. Require native 100-probe exact prefix causality, zero donor calls, no new inference parameters/KV, native bit-exact INT8 export/reload/repack, full repository regression on candidate SHA, independent reproduction/qualification. Stop on nonfinite statistics, guard violations on held-out anchor, budget overflow or custody gap; preserve negatives. No promotion or deployment implied.

The ridge objective is squared logit error, not exact BPB or binary-reward optimization. With current features H and fixed base anchor logits Y0, solve (H^T H/n + lambda_a A^T A/m + lambda I) W = H^T Y/n + lambda_a A^T Y0/m. Recompute statistics after hidden changes; anchor cross-moment is required because features move. The transactional guard is empirical, not a guarantee on unseen anchors. Exact rollback uses transient subspace snapshots rather than pretending floating-point seed subtraction is exact; count those bytes in VRAM. Pure inference footprint is unchanged, but training peak is not yet measured. No exact inner re-solve per perturbation; this is alternating bilevel-inspired learning.

## Observed CPU diagnostic — negative result, 2026-12-07

Frozen protocol SHA-256 before scoring: `b1d2b14ac416f83d83b6fe7000ab3d41bc3f06f52c202322aa28eff2374d8828`. Python/PyTorch CPU sandbox, PyTorch 2.10.0+cpu, pytest 9.0.2, one thread. Command: `python -m pytest -q -s -p no:cacheprovider` — 9 passed in 3.11 s. Standalone only. No native checkpoint, no GPU, no production corpus. **ENGINEERING PASS (standalone); SCIENTIFIC UNVERIFIED (negative CPU diagnostic); DEPLOYMENT NOT AUTHORIZED.**

| Arm | Mean held-out BPB | Exact match | Mean seconds | Mean held-out anchor drift | Anchor violations |
|---|---:|---:|---:|---:|---:|
| Warm start | 18.849809 | unmeasured | n/a | 0 | 0/5 |
| AdamW | 12.359835 | .0125 | .046069 | +.075914 | 3/5 |
| MeZO | 13.148327 | 0 | .033433 | +.698955 | 4/5 |
| Ridge-only | 15.306964 | 0 | .002006 | -.224989 | 0/5 |
| Hybrid | 13.440098 | .0125 | .043236 | +.270613 | 3/5 |

Per-seed raw rows: seed, arm, BPB, exact match, independent anchor drift, calibration drift, seconds, accepted, rejected, attempted solves.

```text
RESULT 11 adamw 6.712204 0.062500 +0.509783 -0.069173 0.043647 27 13 0
RESULT 11 mezo 9.624813 0.000000 +0.530831 -0.204271 0.035341 31 9 0
RESULT 11 ridge 14.810091 0.000000 -0.523665 -0.456728 0.001993 1 0 1
RESULT 11 hybrid 8.974963 0.000000 +0.169796 -0.708304 0.035934 34 6 8
RESULT 23 adamw 12.789384 0.000000 +0.008519 +0.007611 0.045070 13 27 0
RESULT 23 mezo 14.676828 0.000000 +0.018959 -0.029118 0.032763 27 13 0
RESULT 23 ridge 14.779472 0.000000 -0.021160 -0.006485 0.002221 1 0 1
RESULT 23 hybrid 14.061829 0.000000 -0.019941 -0.006730 0.066357 26 14 8
RESULT 37 adamw 15.707446 0.000000 +0.246909 -0.005785 0.049158 5 35 0
RESULT 37 mezo 12.542407 0.000000 +1.229190 -0.051692 0.032749 27 13 0
RESULT 37 ridge 14.132263 0.000000 -0.243098 -0.281745 0.002035 1 0 1
RESULT 37 hybrid 14.555135 0.000000 +1.926057 -0.101087 0.036933 17 23 8
RESULT 53 adamw 16.543514 0.000000 +0.021057 +0.007833 0.045536 4 36 0
RESULT 53 mezo 17.245234 0.000000 -0.127135 -0.024147 0.032637 17 23 0
RESULT 53 ridge 19.213114 0.000000 +0.000000 +0.000000 0.001892 0 1 1
RESULT 53 hybrid 17.735605 0.000000 +0.080975 +0.009458 0.038538 19 21 8
RESULT 71 adamw 10.046629 0.000000 -0.406699 -0.045081 0.046934 16 24 0
RESULT 71 mezo 11.652351 0.000000 +1.842929 -0.341382 0.033675 34 6 0
RESULT 71 ridge 13.599879 0.000000 -0.337024 -0.519577 0.001888 1 0 1
RESULT 71 hybrid 11.872957 0.062500 -0.803821 -0.674640 0.038417 30 10 8
```

Hybrid loses to pure MeZO on mean BPB and to AdamW, exceeds the independent anchor cap in 3/5 seeds despite calibration guard passing all seeds, and achieves only 1/80 exact matches. Ridge-only preserves independent anchors in 5/5 but learns the new domain poorly. This is a reason to stop promotion, not tune against the same holdout. Synthetic rows are not a qualified generalist corpus; actual math_share, fw128, native INT8 and peak VRAM are UNVERIFIED. CPU timings are small and noisy; no training-memory or speedup claim. Next: only under separate authorization and a fresh frozen split, test broader anchor coverage and local feature drift before production qualification. No deployment, external runner, paid API, or native training used.
