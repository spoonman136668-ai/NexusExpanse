# Phase 159 — FreezeOut + stochastic upper LayerDrop

**Scope:** isolated standalone engineering prototype. Not a Nexus model, not a production integration, not a scientific qualification or deployment. The fixture is a small causal raw-byte lag mixer with 4 lower and 12 upper residual blocks; it has no KV cache. Its fixed 32-position projection tiles are shared by every arm to avoid shape-dependent CPU floating-point rounding. They are not a proposed change to Nexus inference.

## Training design

For zero-based optimizer step `s`, planned horizon `T`, and lower layer cutoff `c=ceil(T*f)` with `f=(.30,.45,.60,.75)`, use `lr(s)=lr0*(1+cos(pi*s/c))/2` for `s<c`. Before the update at `s=c`, set LR to zero, clear gradients, freeze the parameters and discard their AdamW moment state. Freeze the embedding with L1; otherwise an upstream trainable embedding would keep the frozen prefix in the backward graph. Reject shared or unassigned parameters. In production, verify tied embeddings, normalization/buffers, adapters, DDP, optimizer/scheduler integration and checkpoint/resume semantics before freezing. Do not silently freeze a tied output head. Frozen blocks still run forward; do not cache across steps without a separate causal, provenance-safe design.

For each upper residual block, sample one independent Bernoulli keep bit per batch using a dedicated seeded CPU generator. During training apply `x + keep*F(x)/(1-p)`; dropped blocks do not execute and receive no gradient or AdamW decay. At eval apply the ordinary `x + F(x)` for all blocks. Scaling preserves the conditional expected residual at a given input, not the expectation of the full nonlinear stack. The flag-off arm consumes no mask RNG draws. No extra model weights, buffers or KV state. The trainer is not serialized into an inference snapshot. A production resumable trainer must persist the optimizer, freeze status, step, data order and mask RNG state; this fixture supports fresh arms only.

## Standalone smoke protocol (not a scored production gate)

Run from this folder: `python -m pytest -q -s` (PyTorch + pytest). Or `python freezeout_layerdrop_trainer.py --steps 32 --seconds 0.25 --layer-drop-prob 0.20 --threads 1 > phase159_smoke.json`. A custom JSON corpus can be supplied via `--corpus`; it needs `train` and `heldout`, each with nonempty string lists for prose, code, instruction, math and calibration. Treat custom data as exploratory unless separately preregistered. Each string is an independent raw UTF-8 sequence, with next-byte targets (first byte is context, no synthetic token). The built-in corpus is artificial, tiny, not a representative language benchmark. No donor. No protected anchor or excluded benchmark pack is loaded.

Fixed smoke settings: five seeds 11,23,37,53,71; width 24; AdamW LR .003; batch up to 4 equal-length rows; identical initial state and deterministic cyclic sample order within each seed, math batches last in each cycle; 32 planned steps; `p=.20`; single CPU thread; 0.25 s fixed wall-clock budget per arm. Rotate arm order. Match actual update count and byte count in the step experiment; independently match wall budget in the time experiment (one whole-step overshoot, record actual time). Same freeze horizon in both regimes; extra wall-budget updates beyond horizon leave lower layers frozen. Time includes training updates, scheduling and RNG but excludes model construction, preparation and held-out evaluation. No warmup is used; first-step costs are included. OS noise and tiny workloads limit timing inference. Report per-seed, per-domain held-out BPB and actual math bytes. Reject a corpus >15% math by raw UTF-8 bytes, any shared 32-byte train/heldout window within a row, identical train/heldout rows, and any update that would exceed the cap. This does not establish production benchmark-pack exclusion.

## Production falsification plan (proposed; do not dispatch without committed preregistration and authority)

**Hypothesis:** progressive freezing plus LayerDrop reduces training wall time by at least 15% at matched update count, without material held-out quality or anchor loss. Test standard (A), FreezeOut (B), combined (C) independently; an optional LayerDrop-only arm is a distinct preregistered ablation, not a substitute control. Freeze actual snapshot/commit/tree, model/data manifests, native layer mapping, seed/split hashes, exact hardware/software, batches/accumulation, optimizer, schedule, LR, precision, checkpoint, wall budget and all evaluation thresholds in a committed preregistration before scored compute. The warm-start checkpoint must have a verified native fw128/fw192 baseline. Fully train the strongest standard control to the predeclared step horizon. Use same initial weights, sample order, information, optimizer family and hardware for all arms; match updates/bytes in the step regime and independently match actual wall time within a predeclared 2% tolerance in the wall regime. Any timing mismatch is invalid, not a win. Allow sufficient duration and preregistered warmup; synchronize device timing, measure end-to-end training including data movement and optimizer updates, report both per-seed seconds and throughput. Use fixed final checkpoints, not best-of-run selection.

**Gate (all five paired seeds, both regimes unless stated):**

- Candidate C matched-step elapsed <=0.85 * A elapsed (15% reduction, equivalent to >=1.17647x throughput at equal bytes). Report B separately and compare C vs B; do not average away failed seeds.
- Aggregate held-out BPB delta <=+0.01 vs A, and each held-out domain delta <=+0.01. Additionally no positive delta for code, prose or non-math instruction under the repository anti-drift rule. Compute aggregate as total held-out negative log likelihood / total predicted bytes / ln(2), not a simple mean of domain BPBs. Report all domains and per-seed values.
- Native fw128 <=+0.01 BPB relative to the warm-start baseline, and report fw192, factual recall, independent multi-language code + syntax/unit checks, non-math instruction/verbal reasoning checks, bounded math, and epistemic calibration/abstention/Harbor-Bridge suite. No proxy called fw128. No regression on protected native suites. Actual math share <=15% by consumed UTF-8 bytes including repetitions; check before training, not merely row counts. Verify zero shared 32-byte windows across protected train/holdout/anchor streams and excluded packs.
- Exact zero added inference parameters/KV bytes, flag-off parity, native INT8 byte repack and replay, exact 0.0 prefix causality on the native 100-probe harness, no donor forwards, and exact frozen tensor values/absent grads. Measure inference at matched shape, snapshot and runtime, report median and dispersion; identical eval graph alone is not a measured 1.00x speed claim. Full final repo regression and build on the exact candidate SHA and required platform(s), independent qualification and owner-controlled acceptance before any promotion.

**Stop/falsify:** a failed paired threshold, missing provenance, protected regression, or unsupported native mapping blocks promotion. Report all negative results, no threshold relaxation, post-result tuning, cherry-picking, or repeated first-use. Any revised hypothesis needs a new preregistration and untouched holdouts. Engineering PASS alone cannot establish the quality/speed hypothesis. Deployment not authorized.

## Recorded standalone engineering run

PyTorch 2.10.0+cpu CPU, Python 3.13.5, Linux x86_64, one thread. `pytest -q -s`: **14 passed in 10.91s**. Synthetic corpus SHA-256: `c1cef54733e4c74d952cbb388c710fa65211c776a3adfc2ced608d673375432e`. Corpus math share 4.865%; maximum consumed share 4.612%. All 30 arms reported zero donor calls. Initial literal-prefix equality tests failed due to shape-dependent rounding; fixed fixture projection tiles and reran all tests without loosening tolerance. The production model and native INT8/KV paths remain untested.

The table records the actual smoke result; BPB columns are domain-specific; aggregate is weighted by predicted bytes. These are exploratory numbers, not a committed production gate.

| Seed | Regime | Arm | Steps | Seconds | Aggregate BPB | Prose | Code | Instruction | Math | Calibration | Math % |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | steps | combined | 32 | 0.183619 | 6.148108 | 5.992899 | 7.141983 | 5.443665 | 6.963857 | 5.974659 | 4.534 |
| 11 | steps | standard | 32 | 0.191353 | 5.777090 | 5.475318 | 6.965070 | 5.014244 | 6.735390 | 5.589539 | 4.534 |
| 11 | steps | freezeout | 32 | 0.180346 | 6.021590 | 5.825689 | 7.092646 | 5.285775 | 6.863393 | 5.841482 | 4.534 |
| 11 | wall | standard | 42 | 0.254580 | 5.413388 | 4.942499 | 6.784074 | 4.616559 | 6.603563 | 5.200325 | 4.612 |
| 11 | wall | freezeout | 43 | 0.252859 | 5.606126 | 5.254379 | 6.900905 | 4.799884 | 6.652142 | 5.395132 | 4.489 |
| 11 | wall | combined | 42 | 0.263524 | 5.705645 | 5.407220 | 6.940965 | 4.906520 | 6.685686 | 5.506661 | 4.612 |
| 23 | steps | combined | 32 | 0.185598 | 6.949081 | 6.626979 | 7.348813 | 6.513041 | 7.660150 | 7.179947 | 4.489 |
| 23 | steps | standard | 32 | 0.193996 | 6.431850 | 6.039564 | 7.002915 | 5.867593 | 7.276094 | 6.676766 | 4.489 |
| 23 | steps | freezeout | 32 | 0.190847 | 6.767392 | 6.414388 | 7.228756 | 6.290080 | 7.532105 | 7.002137 | 4.489 |
| 23 | wall | standard | 38 | 0.255915 | 5.964597 | 5.498503 | 6.696939 | 5.307933 | 7.037141 | 6.182948 | 3.694 |
| 23 | wall | freezeout | 46 | 0.251699 | 5.961000 | 5.470758 | 6.701833 | 5.322736 | 7.075793 | 6.166166 | 4.145 |
| 23 | wall | combined | 45 | 0.255036 | 6.213608 | 5.765362 | 6.858150 | 5.605256 | 7.248577 | 6.451785 | 4.238 |
| 37 | steps | freezeout | 32 | 0.204618 | 6.629243 | 6.363884 | 7.002116 | 6.092475 | 6.187861 | 7.137744 | 4.508 |
| 37 | steps | combined | 32 | 0.177558 | 6.803739 | 6.582675 | 7.130757 | 6.289111 | 6.377536 | 7.290743 | 4.508 |
| 37 | steps | standard | 32 | 0.216063 | 6.243291 | 5.893128 | 6.717613 | 5.674587 | 5.891314 | 6.750018 | 4.508 |
| 37 | wall | combined | 57 | 0.254261 | 5.659699 | 5.154526 | 6.272274 | 4.939470 | 5.449789 | 6.301078 | 4.159 |
| 37 | wall | standard | 38 | 0.254553 | 5.756554 | 5.305530 | 6.359830 | 5.132564 | 5.634502 | 6.249767 | 3.694 |
| 37 | wall | freezeout | 46 | 0.250651 | 5.833361 | 5.364900 | 6.397746 | 5.184720 | 5.522865 | 6.432219 | 4.128 |
| 53 | steps | combined | 32 | 0.146721 | 6.727425 | 6.478017 | 7.188990 | 6.309762 | 6.981410 | 6.905589 | 4.534 |
| 53 | steps | standard | 32 | 0.204030 | 6.203451 | 5.880295 | 6.850730 | 5.701187 | 6.568492 | 6.346334 | 4.534 |
| 53 | steps | freezeout | 32 | 0.181356 | 6.520698 | 6.250802 | 7.051783 | 6.083160 | 6.796756 | 6.671371 | 4.534 |
| 53 | wall | standard | 42 | 0.252200 | 5.617998 | 5.200249 | 6.476454 | 5.010529 | 6.031695 | 5.752135 | 4.612 |
| 53 | wall | freezeout | 38 | 0.255608 | 6.173651 | 5.850500 | 6.823669 | 5.670672 | 6.584940 | 6.306820 | 3.694 |
| 53 | wall | combined | 38 | 0.251686 | 6.394471 | 6.099482 | 6.969410 | 5.905055 | 6.799756 | 6.557141 | 3.694 |
| 71 | steps | combined | 32 | 0.168678 | 6.650648 | 6.325512 | 7.094026 | 6.326888 | 7.044706 | 6.788919 | 4.526 |
| 71 | steps | standard | 32 | 0.209729 | 6.209873 | 5.898563 | 6.787791 | 5.792261 | 6.706694 | 6.295715 | 4.526 |
| 71 | steps | freezeout | 32 | 0.185940 | 6.483622 | 6.175128 | 6.946290 | 6.141385 | 6.898135 | 6.606293 | 4.526 |
| 71 | wall | standard | 42 | 0.255649 | 5.709336 | 5.349034 | 6.533110 | 5.115658 | 6.402977 | 5.763699 | 4.607 |
| 71 | wall | freezeout | 43 | 0.251608 | 5.986855 | 5.645141 | 6.620187 | 5.497521 | 6.555267 | 6.108897 | 4.478 |
| 71 | wall | combined | 54 | 0.253622 | 5.815185 | 5.424995 | 6.580282 | 5.224859 | 6.508543 | 5.941957 | 4.453 |

**ENGINEERING:** standalone PASS. **SCIENTIFIC:** production UNVERIFIED; the synthetic matched-step quality threshold is not met by the candidate. **DEPLOYMENT:** NOT RUN. No native fw128, production timing, full repository regression, or GPU acceptance receipt exists.
