# Phase 122 — preregistered falsification protocol

ENGINEERING: standalone only. SCIENTIFIC: UNVERIFIED. DEPLOYMENT: NOT AUTHORIZED.

## Mechanism and limits
Pre-norm causal transformer; no tokenizer, donor, dropout, adapters or persistent growth state. Depth adds zero-output residual blocks. Output projections receive gradients on the first step; upstream projections receive gradients after the output projections move. FFN splits may be uneven; residual width grows only by integer replication with fixed head dimension and replicated LayerNorm affine parameters. Noise is opt-in and forfeits exact preservation. Fixed context padding ensures identical kernel shapes for prefix probes, not a production performance claim. INT8 tests cover this standalone symmetric per-tensor codec, not the release codec or lossless FP32 restoration. No actual KV implementation; standard target KV capacity is identical to scratch, not to the baby. Optimizer is reset at growth and at the scratch resource midpoint; no optimizer-state morph claimed.

## Frozen standalone diagnostic (not a promotion gate)
Seeds 0–4. CPU FP32, one intra-op thread; batch 10, context 32. Baby (width 8, heads 1, FFN 16, depth 1), target (16,2,32,2). AdamW lr 0.003; next-byte CE. Six synthetic domains: prose, code, instruction, logic, safety, math. Separate lexical templates, no shared 32-byte windows across full train/eval streams, no duplicate cropped records. Each batch exactly one math record; 10% raw training bytes. Evaluate all six domains separately in BPB. No protected release anchor available. No tuning on diagnostic outcomes.

Two independent comparisons: (1) equal estimated matrix FLOPs (24 target steps; grow at half budget, then target steps until no whole target step fits; scratch midpoint optimizer reset); (2) equal 0.35-second CPU training budgets per arm including construction, growth and reset, excluding evaluation. Alternate arm order by seed; report actual steps, FLOPs, time and six domain scores; budget overshoot at most one atomic step (report actual mismatch, do not silently call exact). FLOP estimate counts forward and backward matmuls (6 FLOPs per multiply-accumulate across training, including QK/AV); excludes nonlinearities, padding overhead beyond counted context, optimizer, morph, evaluation and embedding work. Wall time is noisy; report observed difference and do not assert superiority. No GPU savings inferred from CPU. Engineering tests assert mechanics, finite results, budget accounting, and data isolation, not learning gain.

## Actual GPU qualification — NOT EXECUTED
Before first use, commit this protocol and freeze exact accepted Nexus base/target SHA, corpus manifests, six domain splits, fw128/fw192 anchors, excluded benchmark packs and optimizer/data schedules. Require zero shared 32-byte windows across train/eval/anchors/excluded packs, <=15% actual math bytes in every arm, identical data access/order and seed list (0–4), identical target inference structure and matched target initialization distribution, same hardware (RTX 5070 Ti), dtype, context, batch, kernels, optimizer and evaluation cadence. Compare full scratch, progressive growth, and scratch with matched optimizer reset; add depth-only and width-only ablations. Fix growth at 50% budget before training. Independent matched measured FLOP and matched wall-clock runs (within 2% budget, including growth and optimizer overhead for time), plus time-to-quality runs with capped budgets. Record actual GPU hours, energy if available, peak VRAM, per-domain BPB, training bytes, forward/backward counts, uncertainty and all consumed trials. Count actual FLOPs via qualified profiler, not CPU estimate. Use fully trained scratch control and fixed target-quality threshold from independent baseline. Stop on nonfinite values, leakage, preservation >1e-5, prefix drift !=0, donor use, math cap breach or anchor drift >0.01 BPB relative to warm-start snapshot. For scratch growth without warm start compare pre/post morph on anchor as well; do not label synthetic anchor fw128.

Promotion requires: paired mean aggregate BPB improvement >=0.02 in both matched-budget arms, improvement in >=4/5 seeds in both, no mean degradation in any of six domains, and >=20% GPU-hour saving to the same preregistered target quality (all five seeds reach it within cap); fw128 <=+0.01 and fw192 <=+0.01 relative to warm-start; five-pillar release gates including code syntax/unit tests, instruction constraints, calibration/abstention and Harbor-Bridge; 100 strict prefix probes; release INT8 verify/generate/Fast-KV/specialist-bank replay; full regression and independent reproduction on exact candidate SHA. Report per-seed deltas and paired uncertainty; five seeds alone do not establish broad generalization. Fail or remain unverified if any condition is absent. No deployment or promotion from standalone tests.

## Diagnostic accounting correction (before rerun)
The first consumed CPU diagnostic passed 10 tests (7.27 s), with mean growth-minus-scratch BPB per seed at matched estimated FLOPs [-0.286497,-0.793311,-0.579053,-0.343793,-0.688503], and wall time [-0.559069,-0.537568,-0.330045,-0.196877,+0.082308]. It was not qualifying: the sampled bytes had 10% math but source-pool byte cap was not tested. Corrected by using 8 instead of 16 source math records and asserting raw-pool math share <=15%; the training stream still has 10% math. No model, budget, threshold, or optimizer tuning. This rerun is exploratory, not an independent confirmation. All original per-seed/domain results retained in the local first-run log.

## Corrected CPU result — standalone evidence
PyTorch 2.10.0+cpu, pytest 9.0.2, 10 passed in 6.73 s. Maximum width/combined logit delta 4.76837158e-7; depth exactly 0; 100 exact suffix and truncation prefix probes; gradient staging and INT8 replay passed. Source corpus SHA-256 6fb19df40aa08cc462380eee383503bf4269975cdc0f0ce42ee6b462cc65c5b1; held-out corpus SHA-256 c7187b01284e9aa47246d57d59b43da4efa6d40f5171d8292ddbfeff29db3ea2. No donor, no production runner, no GPU, no release acceptance. Results below are synthetic, not fw128.

| Seed | FLOP scratch BPB | FLOP growth BPB | Wall scratch BPB | Wall growth BPB |
|---|---:|---:|---:|---:|
|0|6.043191|5.756694|6.341810|5.594089|
|1|6.142565|5.349254|5.597665|5.238887|
|2|5.979822|5.400769|5.520029|5.679856|
|3|5.748294|5.404501|5.974216|5.796165|
|4|5.987221|5.298718|6.011450|5.556190|
|Mean|5.980218|5.441987|5.889034|5.573038|

Mean growth-minus-scratch domain BPB:

| Domain | Estimated FLOP match | Wall match |
|---|---:|---:|
|Prose|-0.655657|-0.477324|
|Code|-0.257937|-0.267465|
|Instruction|-0.558884|-0.367928|
|Logic|-0.539375|-0.149280|
|Safety|-0.555562|-0.321861|
|Math|-0.661974|-0.312121|

Equal estimated FLOPs: 471859200 per arm/seed; 24 versus 52 steps; mean CPU time 0.085231 versus 0.133284 s (growth slower). Equal wall: mean 0.351561 versus 0.352261 s; 98.6 versus 130.4 steps; mean estimated FLOPs 1938554880 versus 1446248448. Growth wins 5/5 and 4/5 respectively, but wall seed 2 regresses by 0.159827 BPB. FLOP estimate is not GPU time or measured FLOPs. Different numbers of examples seen are intrinsic to this diagnostic; data access distribution is matched, not actual bytes seen. Replicated neurons can remain symmetric when noise is disabled; capacity utilization is unverified. No full model, real holdout, warm-start anchor or release codec was tested. Scientific verdict remains UNVERIFIED.
