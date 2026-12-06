# Phase 84 spaced-repetition CPU development gate

Branch base is `6add32128306c4bfed0f84473e002e57605a5d7b`, annotated
release `v3.16.0`. Freeze source, tests, the [corpus manifest](PHASE84_CORPUS_MANIFEST.json),
and this protocol before scoring seeds 9601–9605. The synthetic raw UTF-8
streams have zero shared 32-byte train/held-out windows and zero shared
windows with the checked-in Phase 30 exclusion fixture. The corpus manifest
binds all streams. The offline full exclusion packs and authentic fw128/fw192
anchors are unavailable in this development run.

Train both arms from scratch with identical initial tensors, a four-layer
dense byte transformer (width 64, 4 heads, FFN multiplier 2, 48-target-byte
context, no dropout, tied readout), 160 AdamW updates (LR 0.002, weight decay
0.01, gradient clipping 1.0), and the same ordered source batches. Each has
8 prose, 5 code, 4 instruction, and 3 math windows per update. Math is 15% of
target bytes and raw window bytes in each arm. Run control first on odd seeds
and treatment first on even seeds. Control is flat streaming. Treatment has
ratio 0.15, capacity 256, minimum gap 16 and at most three reviews per
admission. Starting after a per-domain history of 32 observations, admit
windows between empirical 50th and 85th percentiles of the last 512 losses.
Preferring already-reviewed entries for retention lets their longer
intervals run. Use the fixed ratio calendar with no makeup steps, matching
each replacement's domain, row count, and valid byte count, or using the
whole streaming batch when there are too few eligible windows.

Score the first 40 held-out windows in the same domain proportions. Report
separate domain BPB and byte-weighted aggregate BPB. Require strictly lower
aggregate BPB on at least four seeds and every protected-domain delta
(prose, code, instruction) at most +0.01 BPB on at least four seeds. Report
the joint count and the repository's stricter zero-regression count as
separate outcomes. Require real replay activity on all five seeds and report
admissions, replay updates, per-window reviews, and spacing by review number.
Require zero inference parameter and KV tensor byte deltas on every seed.
The CPU step-time target is a mean treatment/control ratio at most 1.10.
Time includes update and replay bookkeeping, with data-row sampling,
evaluation, and initialization outside the measured interval.

Quantize both arms and require bit-exact INT8 save, restore and rolling
repack. Verify each cache profile independently and record the bounded
ordinary-versus-Fast-KV FP32 probability difference from the different native
kernels. Compare inference state schema and Fast-KV decoding of the same
raw bytes using one discarded warmup and six alternated timed trials per arm.
The expected structural inference ratio is 1.00 because inference runs the
same operations. Report the measured median wall-time ratios separately.
Check the standalone 100-probe script, exact exported prefix probes for each
arm, offline pytest, flag-off byte parity with the base, and reproducible
checkpoint resume. GPU and 122M deployment are unverified.

## Frozen admission correction

The first frozen run at `45d77892ae4ecae1d744e853e553ab634b830dcc`
(record SHA-256 `68c0ef86e8f2af1e9d07c379fee3a356a54e6e3d736e34a0582260b61e5a7f28`)
admitted 15–26 windows per seed and executed zero reviews on all five.
The two arms consequently scored identical BPB. Retain those results in the
receipt as a failed first attempt.

For the same five seeds and acceptance thresholds, replace absolute-loss
history with per-domain loss residuals relative to the median of the current
streaming update. A singleton domain subtracts its previous center and then
updates that center with a half-weighted EMA. Compute the unchanged 50th–85th
percentile bounds from the prior 512 residuals before admitting any windows
from the current update, skipping a zero-width band. Checkpoint the
centers alongside the histories. This addresses the admission lag during
falling training loss. Freeze this correction before independently re-running
all five seeds. No quality-based selection occurred in the first run.
