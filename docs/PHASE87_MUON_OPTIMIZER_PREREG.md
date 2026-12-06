# Phase 87 hybrid Muon CPU gate

Base main and annotated v3.16.0 resolve to
6add32128306c4bfed0f84473e002e57605a5d7b. Reuse the existing Phase 48 Muon
partition, momentum, CLI and checkpoint implementation. Normalize the update
by its Frobenius norm plus 1e-7 using stable two-stage scaling. Use the same
five quintic iterations (3.4445, -4.7750, 2.0315), transposition for tall
matrices, FP32 momentum and sqrt(max(1, rows/cols)) update scaling.

Freeze all source, tests and this protocol before scoring seeds 9901–9905.
Both arms use exactly 160 optimizer updates, width 64, four layers, four
heads, dense FFNs with multiplier two, context 48, tied readout, no dropout.
AdamW control uses LR .002, decay .01. Treatment uses Muon LR .02, momentum
.95, decay .01 for hidden 2D linear matrices, with AdamW LR .002 on embeddings,
readout, norms, biases and every remaining parameter. Both use gradient
clipping 1.0. Initial weights and the source batch order match.
Run control first on odd seeds and treatment first on even seeds.

Each batch contains 8 prose, 5 code, 4 instruction and 3 math windows, so math
is exactly 15% of raw input and target bytes. Use the frozen
PHASE87_CORPUS_MANIFEST.json, derived from the deterministic Phase 84 synthetic
streams. Held-out evaluation has 40 windows in the same proportions, zero
shared train/held-out 32-byte windows, and zero overlap with the checked-in
Phase 30 exclusion fixture. Authentic fw128/fw192 and unavailable external
exclusion packs are unverified.

Require aggregate held-out BPB wins on >=4/5 seeds and protected prose/code/
instruction delta <=+.01 BPB on >=4/5 seeds. Also report joint wins and the
stricter repository zero-regression count. Require zero inference parameter
and KV allocation deltas and strictly lower optimizer tensor state bytes
on all seeds. Count actual AdamW step tensors and momentum/second-moment
tensors, excluding Python object allocator overhead.

Verify each arm's exact weights and optimizer states after restoring at
update 80 and replaying its last 80 updates. These verification updates are
outside the scientific arm and timing budget and are performed for both
arms. Save the 160-step model for scoring, then verify INT8 repack, replay
and 100 exact prefix comparisons per arm. Run the standalone 100-probe
script and bare offline pytest with no warnings. Verify flag-off parity
against main and native CLI save/resume, cosine scheduling, gradient
accumulation/checkpointing and VICReg. BoundaryKVCache qualification uses
its pinned separate Phase 81 implementation with this optimizer, without
altering that branch or introducing runtime coupling.

Report CPU mean update time ratios, including optimization and excluding
data row selection, setup, evaluation, export and resume verification.
Decode speed is reported as an additional matched-geometry diagnostic.
GPU and 122M deployment remain UNVERIFIED. No release or main merge.
