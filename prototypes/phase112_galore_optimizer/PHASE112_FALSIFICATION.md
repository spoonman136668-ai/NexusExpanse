# Phase 112 — GaLore optimizer falsification contract

ENGINEERING: PASS (8 standalone CPU tests). SCIENTIFIC: UNVERIFIED. DEPLOYMENT: NOT AUTHORIZED.

## Design and limits

GaLore-style projected AdamW for hidden linear FP32 weights. Left projection for wide/square matrices, right for tall matrices. Refresh every 200 gradient-bearing steps by compact SVD, default rank floor(min(m,n)/8), scale 1.0. Moments and local bias-correction age reset on refresh (explicit variant, not claimed to be identical to upstream GaLore). Dense parameters remain trainable; each projected adaptive update has rank at most r, but accumulated updates across different bases can be full rank. Decoupled decay is applied to the entire matrix. Stock AdamW handles excluded parameters; flag-off creates native AdamW directly. Explicitly exclude custom heads via `exclude`. FP32 projected parameters only; BF16 autocast with FP32 master parameters requires separate qualification; AMP/GradScaler integration, distributed/sharded, fused/capturable and mixed-device execution are not qualified. No runtime/model changes, donors or cache hooks.

For an m-by-n matrix, persistent FP32 projected storage is 4*r*(min(m,n)+2*max(m,n)) bytes, including the basis. AdamW moments are 8*m*n bytes plus step scalar. Square rank d/8 yields 8x moment-only and 5.33x including the projector; rank d/4 yields 4x and 2.67x respectively. Exclusions, gradients, weights, activations and SVD workspace reduce end-to-end savings. Compact SVD still allocates dense factors transiently and may cause a peak VRAM or refresh-time regression. No total VRAM or speed gain is assumed.

## Frozen local smoke protocol (not a scientific qualification)

Seeds 11, 23, 37, 41, 53. Same initial model, raw byte train/eval arrays, order, 60 optimizer steps per arm, batch 6, length 24, FP32 CPU single thread, AdamW lr 0.003, decay 0.01, betas (0.9, 0.999); GaLore divisor 8, refresh every 10 steps to exercise refresh, scale 1. No hyperparameter tuning. Synthetic six-domain ASCII strings with distinct train/eval documents, no shared 32-byte windows (checked). Per-domain and macro held-out BPB (cross-entropy / ln 2), per-seed paired deltas and median optimizer-only step timing; actual unique state storage. Math share is measured in bytes; cap 15%. Report results even if negative; test only finite and valid measurements, not scientific equivalence. This is not fw128, real generalist data, GPU timing or a trained 122M baseline. CPU synthetic results cannot pass production science.

## Proposed actual qualification (freeze exact source manifests and commit before first use)

Five matched seeds above; identical accepted warm-start snapshot, byte corpus, batch order, context, update count, LR schedule, clipping, precision and hardware; no donors. Control native AdamW vs candidate GaLore divisor 8, T=200, scale=1. Separate equal-compute sensitivity if step-time differs; no test-driven tuning. Pin code/tree, runner identity, driver, torch/CUDA versions, snapshot SHA256, all train/eval/anchor manifests; exact zero shared 32-byte windows including excluded benchmark packs. Verify math bytes <=15% before compute, including sampling multiplicities. Freeze budget, stop at OOM, nonfinite or invariant failure; preserve all consumed seeds and negatives.

Pass only if every seed: eligible 2D persistent state reduction >=3x including basis; whole optimizer CUDA allocated-state reduction >=3x (report also full training peak and SVD refresh peak; must fit 12 GiB and not exceed control); CPU and synchronized GPU median end-to-end step-time candidate/control <=1.25, report p95 and refresh/non-refresh separately; held-out BPB across six domains (prose, code, nonmath instruction, science/world, math/logic, calibration/safety) macro delta <=0, no code/prose/nonmath instruction regression, each other domain <=+0.01; fw128 drift <=+0.01 vs warm start; fw192 report separately; all five-pillar task checks and safety suites no regression. Require full repo regression and 100 exact prefix probes, INT8 snapshot replay, inference parameter/cache identity and paired inference timing (1.00x structural path; measured median within 2% noise, no material regression). Record per-seed results and independent reproduction; no promotion on smoke results. Real data, anchor and runner manifests remain unbound: qualification is NOT EXECUTED. No integration, release, or deployment authorization.

## Local observed receipt (PyTorch 2.10.0+cpu)

8 passed in 3.10 s. Eligible state reductions 5.3305x (64x64), 6.8506x (32x96 and 96x32). Whole tiny model state: 175916 vs 141612 bytes (1.2422x). Synthetic source math 8.1481%; sampled math 8.0556%. Data SHA256 `974ad555d95cfd905fc04a9787e7456dbc66fee617243b92d08704e692fe2602`. Zero shared 32-byte windows on source documents. Exact CPU resume and 100 same-shape suffix mutation probes pass. No GPU/real fw128/INT8 or production KV tests.

| Seed | AdamW macro BPB | GaLore macro BPB | Delta | CPU optimizer step ratio |
|---|---:|---:|---:|---:|
| 11 | 4.479379 | 4.558898 | +0.079519 | 1.642x |
| 23 | 4.542943 | 4.618714 | +0.075770 | 1.602x |
| 37 | 4.600058 | 4.622076 | +0.022018 | 1.620x |
| 41 | 4.395029 | 4.535831 | +0.140802 | 1.614x |
| 53 | 4.470007 | 4.566403 | +0.096396 | 1.698x |

| Domain | AdamW mean BPB | GaLore mean BPB | Delta |
|---|---:|---:|---:|
| calibration | 4.451864 | 4.523601 | +0.071737 |
| code | 4.759171 | 4.736666 | -0.022505 |
| instruction | 4.259652 | 4.273682 | +0.014030 |
| math | 4.504615 | 4.877834 | +0.373219 |
| prose | 4.496374 | 4.550090 | +0.053716 |
| science | 4.513225 | 4.520434 | +0.007208 |

Mean macro BPB 4.497483 vs 4.580384. Median paired optimizer-only time ratio 1.620x. Negative smoke: every seed macro worsened; do not promote. Local test source hashes frozen before execution: optimizer `15e5d2424111650b73248062c431ea3733e2d6cd1922e7863bda05b19e5b2d15`, tests `4848bb4542be450ec2b0fbd52dc4947a38995d488109c6ecdd2922afa1263ee1`, pre-result protocol `158fc69cb96fc82c60718ed8f35088892cccc0b4579774caacfd7968a02aba88`. Timing is illustrative CPU only, not qualified throughput.
