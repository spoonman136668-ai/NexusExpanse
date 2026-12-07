# Phase 114 — standalone-only / SCIENTIFIC UNVERIFIED

## Frozen CPU smoke protocol (before execution)
Five seeds 11,22,33,44,55; CPU FP64, one thread, 12 inputs / 5 outputs;
96 domain rows, 48 protected rows, 64 independent domain and 64 independent
anchor evaluation rows. Synthetic linear regression, no real corpus or BPB.
Both arms start from identical weights and fixed bias; identical ridge 0.3 and
anchor 2.0, same sum-of-squares objective. AdamW lr 0.03, 300 full-batch steps,
weight decay zero (explicit ridge loss, no double regularization). Ridge gets one
pass over each stream, no backward. Record elapsed collection+solve+copy vs
optimizer construction+updates, held-out MSE, anchor-output MSE and train objective.
No timing or held-out quality assertion; objective cannot exceed AdamW +1e-9.
The smoke is not compute-matched or a speed prediction for the full model.

## Objective and limits
Minimize ||HW-Y||² + lambda_anchor||A(W-W0)||² + lambda_reg||W||²,
where Y excludes the fixed bias. W uses [input,output] order. Positive ridge
makes the exact-real-arithmetic objective strictly convex; FP64 solve is numerical.
Streaming Gram/cross moments are sufficient; order changes rounding. This is
batch-equivalent streaming ridge, not inverse-updating online RLS. Neither
cross-entropy nor nonlinear multi-layer adaptation is globally solved. Existing
FFN-down targets must be explicit target activations/residuals; byte labels can
be one-hot regression targets, not a guarantee of improved BPB. Use frozen
upstream features, native causal alignment and padding/boundary filtering.
No donor execution. Do not train multiple interacting layers from stale features.
CPU accumulation uses 8*(2*d*d+d*out) bytes plus W0, batch and solve workspace;
this is not a guaranteed VRAM saving, and solve cost is cubic in input width.
Native INT8 codec, native KV and real prefix checks are not exercised here.

## Proposed full falsification gate — NOT authorized or run
Before scored compute commit exact accepted base SHA/tree, runner/hardware,
checkpoint and corpus SHA-256 manifests, split IDs, target extraction rule,
selected layer/bias, dtype, anchor Gram provenance, fixed lambdas and stop budget.
Train/eval/anchor/excluded benchmark packs: zero common 32-byte windows.
Math share = actual math/formal UTF-8 bytes / total training UTF-8 bytes <= 0.15,
including anchor and repeated AdamW exposure; fail closed before GPU dispatch.
Five paired seeds 11,22,33,44,55, same native frozen backbone/readout and causal
features, no donor. Arms: unchanged base, tuned-on-disjoint-dev AdamW (same
quadratic target objective, full-batch or minibatch schedule frozen before test),
unanchored ridge, anchor ridge. Also strong native CE AdamW baseline; report
matched-data and matched-wall-time separately; no tuning on evaluation results.
Select lambdas and AdamW schedule only using disjoint development data.
Measure per-domain adaptation BPB = summed byte CE / (ln(2)*scored bytes),
fw128/fw192 drift vs warm-start checkpoint, wall time including feature
extraction/transfer/anchor/solve/export, peak allocated and reserved CUDA VRAM
(reset peak before each arm, synchronize), CPU RSS, and all seeds individually.
Proposed gain gate: anchor ridge mean adaptation BPB >=0.01 lower than strongest
AdamW control, >=2x median end-to-end speed, peak allocated AND reserved VRAM
no greater than control, fw128 drift <=+0.01 BPB every seed, no code/prose/non-math
instruction regression versus control; score all five pillars independently,
including calibration/abstention/Harbor-Bridge and bounded math. Independent
reproduction required. No native gain inferred from synthetic MSE or timing.
Require native zero donor receipts, 100 exact prefix probes, exact native INT8
repack/reload, unchanged parameter/cache counts, flag-off parity and full final
regression on candidate SHA/platforms before separately authorized acceptance.
Any failure, missing provenance or budget overrun blocks promotion; preserve
all negative results; no post-result threshold changes or automatic retry.

## Observed standalone CPU receipt
PyTorch 2.10.0+cpu, pytest 9.0.2; 9 passed in 3.46 s. No CUDA.

| Seed | Ridge s | AdamW s | Ridge held MSE | AdamW held MSE | Ridge anchor MSE | AdamW anchor MSE |
|---|---:|---:|---:|---:|---:|---:|
|11|0.001185|0.133910|0.21544289|0.21544289|0.15538021|0.15538023|
|22|0.000728|0.111982|0.15290971|0.15290973|0.20223577|0.20223575|
|33|0.000638|0.127786|0.15215909|0.15215909|0.12825611|0.12825610|
|44|0.000785|0.099612|0.15684040|0.15684041|0.27175373|0.27175374|
|55|0.000680|0.120687|0.12761559|0.12761560|0.05829213|0.05829213|

ENGINEERING: standalone PASS; SCIENTIFIC: UNVERIFIED; DEPLOYMENT: NOT RUN.
CPU wall time excludes real backbone feature extraction; no native BPB, VRAM,
fw128, corpus math-share, or native export receipt. No claim of scientific gain.
