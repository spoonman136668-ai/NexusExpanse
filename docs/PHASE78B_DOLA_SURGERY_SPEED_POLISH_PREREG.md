# Phase 78b CPU speed-polish protocol

Branch directly from d4c30f14caf169bcfbb83dfb1255908fa710d285. Preserve its
receipt and all protected branches. Freeze this source and protocol before
the five-seed comparison, using Phase 78 seeds 9001–9005, FIT updates,
geometry, edit/anchor/paraphrase fixtures and corpus digests unchanged.

The new multi-layer default is 28 target updates, with the existing CLI
override. After three consecutive loss improvements <=1e-3, stop and restore
the best observed residual. The unchanged single-layer CPU legacy path
keeps its original 24 steps and archive parity. A controlled regression test
uses null_reg=10 to check direct improvement and <=+.01 BPB synthetic anchor
drift at the new default. The scientific comparison retains the original
null_reg=.1 and preserves negative results.

Build each Phase 78 common snapshot once, then use fresh baseline and
treatment subprocesses against the exact same bytes. Alternate their order
by seed. Record target optimization time separately via a timing wrapper,
total edit-compute time, direct and paraphrase scores, protected-domain
scores, exact export replay and the actual early-stop count. Compare the
new default directly to the baseline 40-step default without relaxing
the +.01 anchor bound or the no-loss direct absorption comparison.

For upper DoLa taps, cache the FP32 shallow log-probabilities and invalidate
them only when that tapped upper residual updates or the cursor resets.
A cache bypass supports exact paired regression and timing comparisons.
FP32 storage preserves the original contrast arithmetic even on BF16
models. The extra vector is 1024 bytes and does not add attention KV.
The existing shallow residual remains present. Lower taps and contrast-off
paths keep their computation. The Phase 78 upper-DoLa post-eviction snapshot
restriction carries forward; fresh and pre-eviction restore reconstructs
the cache from observed bytes. Report this limit explicitly.

Compare cached and uncached upper DoLa at tap 4 for each trained CPU fixture.
Use two warmups and eight repeated 24-byte traces per timing call, alternating
four arm-order rounds. Report a disabled-DoLa arm and old-source worker
timings as well. Require exact cached/uncached logits on full observed
sequences, ordinary and Fast-KV options, lower and upper taps. The original
controlled factual fixture uses tap 3 and must retain 10/10 correctness.

Run all standalone 100-probe causality checks, native INT8/Fast-KV replay,
flag-off snapshot/CLI/legacy-edit parity and bare offline pytest with zero
warnings. Report CPU quality/safety and speed separately. CUDA surgery
<5.0s (target optimization <4.2s), GPU DoLa <=1.10x (polish target <=1.05x),
authentic fw128 preservation and 122M/135.5M deployment remain UNVERIFIED
pending the owner's target-hardware check.
