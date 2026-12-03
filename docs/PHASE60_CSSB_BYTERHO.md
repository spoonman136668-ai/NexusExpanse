# Phase 60 cached stem and Byte-Rho

Phase 60 extends native warm-start `train` from v3.15.0. Use the same source
snapshot and context for all arms. Select AdamW, WSD and EMA explicitly for
the GPU comparison.

```sh
python -m nexus_expanse.cli train --device cuda --dtype bf16 --use-sdpa \
  --init-snapshot base.pt --train-file fit.bin --eval-file held.bin \
  --directory nexus_out --optimizer adamw --lr-schedule wsd --ema-decay .98 \
  --cache-stem-layers 9 --byte-rho-topk .30 --byte-rho-anchor .05 \
  --until-complete --save-snapshot trained.pt --snapshot-quant int8
```

The numeric stem depth freezes the first nine of sixteen blocks, as well
as byte and position embeddings. Every remaining block and the readout
train, including the six indexed 10 through 15 in the zero-based model.
The final normalization also trains. A tied source readout is copied into
the native untied readout so the embedding can remain frozen. Cached
training does not change the unified archive format. Use an already untied
snapshot for the matched GPU experiment.

The cache builds in `<training-directory>/stem_cache`, which is
`nexus_out/stem_cache` in the example. It memory-maps BF16 hidden shards,
with optional FP32 per-byte cross-entropy from the frozen baseline. A
single pass computes the stem and, for Byte-Rho, feeds the unrounded hidden
state through the frozen upper stack for its reference scores. The upper
training pass reads the stored BF16 boundary and does not call the stem.
A reference-free cached run omits the upper pass at cache construction.
The manifest binds the source snapshot, training corpus hashes, layer cut,
window geometry, precision, backend, and each shard's hash. A fresh
training slice verifies the cache before reuse. It replaces a stale
managed cache between runs. Shards are discarded after a verified
completed run, while the manifest remains. A 45 MiB corpus at width 1024
needs about 90 GiB of BF16 hidden storage before reference scores.

For Byte-Rho, select ceil(top fraction × valid bytes) per sequence by
current loss minus the cached reference loss. Exact ties favor the earlier
position. Sample ceil(anchor fraction × valid bytes) uniformly without
replacement from the remaining bytes, capped at their count. The sampled
remainder receives its inverse inclusion probability. All valid bytes
contribute to the normalization denominator. Anchor selection uses an
isolated PRNG keyed by the seed and planned microbatch index.
`--byte-rho-skip-threshold` uses the nearest-rank 20th percentile of up to
256 preceding means after five observations. Below-threshold microbatches
do not backpropagate. If no microbatch contributes, optimizer and EMA
updates are skipped, while the WSD cursor still advances. Resume restores
the rolling history and actual optimizer update count.

The stored BF16 boundary matches an explicit BF16 cast before the same
native upper stack. Original FP32 boundaries can differ by rounding.
INT8 replay checks repeatability after quantizing the stitched model,
which is a different quantization boundary from FP32/BF16 training.

## Required live qualification

Use the exact 139M, width 1024, 16-layer, context 512 specialist and
generalist inputs on the 12 GiB RTX 5070 Ti with native CUDA BF16.
Register five fixed seeds and bind each base snapshot, FIT/held corpus,
fw128 anchor, greedy ladder pack, optimizer/WSD/EMA settings, wall timing
method and checkpoint schedule before first use of the held results.
Use identical data order and non-treatment settings within each seed.
Arm A uses full training, arm B uses the cached stem with dense loss, and
arm C adds Byte-Rho at 0.30/0.05 with the skip ablation disabled. Count all
cache construction and training time. Record both first time to arm A's
final validation BPB and held metrics at equal wall-clock budgets.
Require at least four of five seeds at or below 0.45 times the baseline
GPU time to that target. At equal time require at least four of five
held-BPB wins, match or improve greedy ladder exact match, and keep fw128
anchor drift at or below +0.01 BPB. Keep offline engineering evidence and
GPU scientific results separately. Phase 61 remains conditional on this
gate.
