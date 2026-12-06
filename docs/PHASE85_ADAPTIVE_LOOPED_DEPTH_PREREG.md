# Phase 85 CPU preregistration

Base v3.16.0 is 6add32128306c4bfed0f84473e002e57605a5d7b.
Freeze this source before scoring seeds 9701–9705. Reuse the deterministic
Phase 84 synthetic stream construction with its independent prose, code,
instruction and math splits. Corpus hashes are in PHASE85_CORPUS_MANIFEST.json.
Both arms use 160 AdamW updates, LR .002, decay .01, clip 1.0, width 64,
four layers, four heads, context 48, FFN multiplier two, no dropout. Each
batch has 8 prose, 5 code, 4 instruction and 3 math windows, so math is 15%
of raw bytes. Evaluation uses 40 held-out windows with the same proportions.
Control runs first on odd seeds. Treatment runs first on even seeds.

Treatment repeats layers [1,3) using frozen first-pass K/V, an additive
zero-initialized step vector and sigmoid(-3) residual blend. A causal
cumulative-rank gate with fraction .5 selects positions. Its zero-initialized
linear score trains through a straight-through unit multiplier. Rank ties
are included. Score only current/past positions. Report actual activation.
The present implementation evaluates refinement queries in fixed sequence
geometry and gates their residual output. Cache-enabled decode rebuilds
the observed window into the existing allocations before reading their
first-pass K/V, so report the resulting latency honestly.

Require aggregate BPB wins and protected prose/code/instruction delta <= .01
on at least four seeds each. Report the joint count and stricter zero-regression
count too. Require <=1% extra parameters, zero additional persistent KV bytes,
100 exact prefix comparisons per arm, exact INT8 repack and replay separately
for ordinary and Fast-KV profiles. Report train and decode timing ratios.
The native kernels may differ in FP32 operation order across cache profiles.
GPU/122M, authentic fw anchors and unavailable external exclusion packs are
unverified. BoundaryKVCache is absent from this branch baseline.
