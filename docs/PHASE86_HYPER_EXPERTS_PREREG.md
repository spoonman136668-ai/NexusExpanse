# Phase 86 CPU development preregistration

Base main and annotated v3.16.0 resolve to
6add32128306c4bfed0f84473e002e57605a5d7b. Freeze source, tests, and the
PHASE86_CORPUS_MANIFEST.json before scoring seeds 9801–9805.

Both arms train from identical shared initial tensors for 160 AdamW
updates at LR .002, decay .01, clip 1.0. Model geometry is width 64,
four layers, four heads, dense FFNs with multiplier two, context 48,
tied readout and no dropout. Each batch has 8 prose, 5 code,
4 instruction and 3 math windows. Math occupies exactly 15% of
raw window bytes and target bytes. Streaming order and steps match.
Control runs first on odd seeds, treatment first on even seeds.
Use the frozen synthetic Phase 84 corpus construction and its
zero shared 32-byte train/held-out window audit, including the checked-in
Phase 30 exclusion fixture. Unavailable external exclusion packs and
authentic fw128/fw192 retention remain unverified.

Treatment uses rank 8, decay .05 on the upper two FFNs. Each layer has
its own U/V and LayerNorm-plus-linear generator with tanh gating.
V starts at exact zero. Initialization uses an isolated seed derived
from the model seed so shared weights and training RNG stay identical.
The gist consumes normalized FFN inputs and uses the same sequential
FP32 recurrence in sequence, cache rebuild, and incremental execution.
Gists reset on context rebasing, and snapshot restore reconstructs them
from the saved context. They occupy constant state separate from K/V.
Report those bytes explicitly. Ordinary and Fast-KV and candidate fork
paths all apply the patch.

Score 40 held-out windows in the same domain proportions. Quality requires
aggregate BPB wins on at least four seeds and per-seed protected prose,
code and instruction regression <= +.01 on at least four seeds. Report
joint and stricter zero-regression counts. Specialization requires nonzero
patch norms and nonconstant domain-conditioned gates on every seed.
Report pairwise cosine similarities and their variance for prose/code/math.
Require <=3% parameter overhead and zero added K/V bytes on every seed.
Report training and decode wall-time ratios, with target <=1.15x.
Time replay bookkeeping/patch computation as part of updates, excluding
source row selection, initialization, evaluation and export. Decode
timing uses one discarded warmup and six alternating trials.

Engineering requires the bare offline suite with zero warnings, standalone
100-probe prefix script, 100 exact exported prefix comparisons per arm,
zero-shock/EMA parity, bit-exact INT8 repack/replay, zero donor execution,
explicit flag-off parity and exact resume. Native CPU ordinary/Fast-KV
kernels may differ from each other within 1e-5, while each restored cache
profile must replay bit-exactly. BoundaryKVCache is a separate development
implementation absent from main. Qualify an explicitly recorded detached
compatibility overlay without merging its branch or adding a runtime
dependency. Report GPU/122M deployment as UNVERIFIED.
