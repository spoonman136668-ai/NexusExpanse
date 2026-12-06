# Phase 89 differentiable product-key memory CPU gate

Base main and annotated v3.16.0 resolve to
6add32128306c4bfed0f84473e002e57605a5d7b. Freeze all source, tests and
PHASE89_CORPUS_MANIFEST.json before scoring seeds 10101–10105.

Both arms train for exactly 160 AdamW updates at LR .002, decay .01,
clip 1.0, with identical shared initial tensors and source batch order.
Geometry is width 64, four layers, four heads, dense FFN multiplier two,
context 48, tied readout and no dropout. Each batch has 8 prose, 5 code,
4 instruction and 3 math windows, so math is exactly 15% of raw input
and target bytes. Control runs first on odd seeds, treatment first on
even seeds. Use the deterministic Phase 84 synthetic stream construction
and frozen manifest. Held-out scoring uses 40 windows in the same domain
proportions with zero shared train/held-out 32-byte windows, also excluding
the checked-in Phase 30 fixture. Full unavailable external exclusion packs
and authentic fw128/fw192 anchors remain unverified.

Treatment adds one PKM at zero-based layer 3, with 64 keys per side,
4096 value slots, top-k 8, query width 64 and value width 32. Initialize
all PKM tensors using an isolated generator after the shared model has
initialized. The scored treatment uses the default nonzero output
projection. The optional zero-init output projection is tested separately
for exact bolt-on parity. Form only the two 64-element score vectors and
the 8x8 candidate grid. Resolve ties by ascending flattened slot ID,
matching brute-force Cartesian selection.

Match the shared dense backbone, data and optimizer-step budget. Report
the extra lookup/projection work in measured timing and operation/parameter
accounting. Each position reads exactly eight value rows. Key scoring,
query/output projections and query norm are dense. The current AdamW
optimizer has dense table gradients/state and applies weight decay to the
whole table. Sparse reads provide a distinct activation count from optimizer
update work; report both. Count distinct value rows per training batch,
unique slots and percentage over training, held-out evaluation and their
union, maximum slot frequency and entropy-effective occupied slot count.
Instrument the original lookup once per forward, including logging cost
in timing, and exclude resume/export checks from usage counts.

Require aggregate held-out BPB wins on >=4/5 seeds and protected
prose/code/instruction delta <=+.01 on >=4/5 seeds. Report joint and
strict zero-regression counts. To operationalize broad usage before scoring,
require union occupancy >=10% and held-out effective occupancy >=32 slots
(four times top-k) on all five seeds. Preserve raw usage metrics regardless
of that diagnostic. Require zero added KV bytes on all seeds. Report total
and active parameter counts, INT8 sizes and mean CPU train/decode ratios.

Verify each arm's exact training weights and optimizer state after
restoring its update-80 checkpoint and replaying 80 updates outside the
scored/timed budget. Verify bit-exact INT8 repack and replay for each
cache profile, 100 exact prefix probes per arm, the standalone 100-probe
script, native CLI exact resume and flag-off parity, and bare offline pytest
with zero warnings. Ordinary/Fast-KV kernels can differ from each other
within 1e-5 due to baseline FP32 operation ordering. BoundaryKVCache is
absent on main and is qualified via an explicit pinned detached integration
overlay without modifying its protected branch. GPU/122M and real factual
retention at scale remain UNVERIFIED.
