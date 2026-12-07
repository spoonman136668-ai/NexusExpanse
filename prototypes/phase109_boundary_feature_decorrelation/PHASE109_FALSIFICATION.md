# Phase 109 — standalone; SCIENTIFIC UNVERIFIED

Training-only VICReg-style variance/covariance, not full paired-view VICReg.
Centered sample covariance uses N-1 normalization, not Pearson correlation.
Epsilon 1e-4; skip N<2. Use observed boundaries, not future target bytes.
`--decorr-coeff` defaults to 0.0; this is a proposed CLI integration, not an
actual change to Nexus CLI. Call only from training loss, not inference.

## Frozen toy diagnostic

CPU seeds 11,22,33,44,55; identical initial weights and batches, 100 AdamW
steps, LR .003, batch 16, 24 bytes per row. Independent synthetic ASCII
train/eval generators; complete duplicate rows removed from eval. CE versus
CE + .5*(variance + .1*covariance). Require finite held-out BPB and rank,
higher mean effective rank and improvement in >=4/5 seeds. Rank = exp of
Shannon entropy of centered singular values. BPB is descriptive, not a pass
claim. No math content; not generalist qualification. No post-result tuning.
Run `python -m pytest -q -s` from this directory.

## Proposed full-model falsification gate — not executed

Before training, freeze owner-approved code/tree SHA, base snapshot, corpus
and split hashes, boundary rule and selected upper layer, five paired seeds
(11,22,33,44,55), optimizer, budgets, hardware and coefficient. Match warm
start, training bytes/order, updates, precision and evaluation in both arms.
Primary candidate .5*(variance + .1*covariance); no holdout tuning. Use actual
observed upper boundaries and log sample counts; skip N<2.

Report paired per-seed and mean deltas, SD and confidence intervals. Require
>=10% mean relative effective rank gain and >=4/5 positive paired deltas on
fixed held-out boundary samples (same N and layer); report std distribution
and covariance. Require no mean BPB regression in any of six held-out domains:
world knowledge/prose, science, multilingual code, non-math instruction,
verbal reasoning, bounded math/logic. Weight BPB by actual bytes. Require
fw128 drift <= +0.01 BPB versus warm start on every seed; report fw192.
Math share <=15% by UTF-8 training bytes. Require zero shared 32-byte windows
across train/eval/anchors/excluded benchmarks. Freeze source manifests.

Training median step-time ratio <=1.05 including backward and optimizer;
synchronize GPU, warm up and alternate arms; log peak VRAM, boundary counts.
FP32 covariance costs O(N*d*d) compute and O(d*d) transient storage. No new
inference params/KV bytes; identical inference graph and nominal 1.00x cost.
Measure decode throughput and noise; exact wall-clock identity is not a
credible guarantee. Exact flag-off logits/loss/grad/update/export parity;
100 strict zero-drift prefix probes, INT8 snapshot/repack parity, full repo
regression, epistemic/abstention/tool-firewall/Harbor-Bridge checks; report
`donor_forward_calls == 0`. Compare inference parity at identical weights.
No promotion if any gate fails or is missing. Variance-only/covariance-only
ablations in separately authorized matched DEV runs. Preserve negatives;
rank alone does not demonstrate reasoning or generalization.

ENGINEERING: standalone only. SCIENTIFIC: UNVERIFIED. DEPLOYMENT: none.

## Observed standalone receipt (CPU, PyTorch 2.10.0+cpu)

13 passed in 4.40 s; no seed replacement or tuning. Rows: seed, CE BPB,
decorrelation BPB, CE rank, decorrelation rank.

| Seed | CE BPB | Decorr BPB | CE rank | Decorr rank |
|---|---:|---:|---:|---:|
|11|0.746728|0.783368|7.853184|9.580361|
|22|0.734143|0.770163|7.554404|7.882992|
|33|0.734388|0.765445|4.092720|7.440686|
|44|0.736413|0.768921|7.210876|8.921207|
|55|0.733347|0.776600|7.043685|9.291604|
|Mean|0.737004|0.772899|6.750974|8.623370|

Toy rank +27.73%, BPB +0.035895 (+4.87%, worse); all five seeds regress
on BPB. Diagnostic rank gate PASS; toy prediction-quality outcome NEGATIVE.
Do not promote. Full-model science UNVERIFIED. The auxiliary loss couples
training gradients across boundaries; causal forward logits remain isolated.
Exact inference wall-clock speed, GPU numerical stability, production KV,
full regression, export and real six-domain BPB remain unverified.
