# Phase 77 local byte shell CPU development preregistration

Freeze this protocol, the runner and implementation on a clean direct child of Phase 71 `f2be574d721b4e677d3d2fe2eeaa585c3e0ef032` before measuring. The runnable branch keeps the raw-byte vocabulary and Phase 71 boundary detection. This experiment is a synthetic CPU development comparison. Live generalist qualification requires real anchors and separately authorized GPU and five-pillar evidence.

## Architecture and fixed arms

- Both arms use 16 Transformer blocks, four upper heads, tied readout, Monarch FFNs with multiplier two, a 220-byte cache, structural boundaries and a maximum stride of 16. Both run the same unused-statistic fix so it contributes equally to timing.
- Arm A uses width 128, a 96-wide stem and cut four, reproducing the Phase 71 architecture with a 3/4-width lower stem. Arm B uses a 120-wide boundary stream and a 112-wide shell with kernel five. Arm B automatically uses cut zero, which sends all 16 Transformer blocks only the boundary stream. Each shell block uses RMSNorm, left-only depthwise convolution, and a bias-free gated mixer with a half-width hidden projection. Both arms contain exactly **1,202,513 parameters**. Widths were fixed using parameter counts before timing or BPB measurements.
- Enable a new shell from the training CLI with `--local-byte-shell --local-conv-kernel 5`. The snapshot records the architecture for verify, generate and verified search. A boundary cut of zero is valid and the default cut resolves to zero for a shell. A positive cut is rejected. The cache keeps a normalized `K−1`-vector ring for each local block. Rolling snapshots and entropy forks preserve both rings.
- Vectorized convolution is used in training. Full evaluation, single-byte streaming, and Fast-KV share the scalar inference geometry to require exact logits across the inference paths.

## Frozen comparison

- Seeds are 8901 through 8905. Reuse the deterministic Phase 65 FIT/CHECK corpus and its committed manifest. The four domains have exact raw-byte proportions 40% prose, 25% multilingual code, 20% non-math instruction and 15% math. Verify every pair of stream window sets shares zero 32-byte windows. Record pack digests and exact overlap counts when external exclusions are supplied. Missing standard exclusion files remain unverified and only the synthetic comparison is scored.
- Match sampled byte windows, batch size and optimizer. Each update uses 20 windows of 48 labeled bytes sampled with the inherited Phase 71 fixture, balanced 8/5/4/3 by domain. Initialize AdamW at LR 0.003, discard an independent two-update warmup, and time 64 updates per arm from a fresh seeded initialization. Alternate arm order between seeds. Use one CPU thread, a monotonic nanosecond clock, no scoring or test process during timed training, and all 64 measured steps in the ratio.
- Equal-wall budget is the smaller 64-step total time across arms for each seed. Use each prefix of measured updates that fits the budget and deterministically recreate its terminal model when needed. Evaluate disjoint CHECK bytes by domain with cross-entropy divided by log two. Record both equal-step and equal-wall metrics, counts and timings. Wall-clock speed must be at most 0.75× on at least four seeds. Equal-wall aggregate BPB must improve strictly with zero code, prose or instruction regression on at least four seeds.
- For each seed and domain fill the runtime's cache with the first 220 CHECK bytes and account for allocated attention keys and values, the carried boundary vector and both local rings. Report other cache tensors separately. Use a dense 16-layer width-128 comparator with the same context. Over the four domain fills require at least 40% reduction against Arm A and at least 75% against dense on all five seeds.
- Engineering requires a zero-warning `pytest -q` pass, zero donor forwards, zero-discrepancy 100-probe reports for dense, boundary, narrow and shell, and exact cached decode, INT8 repack, CLI verify and restored rolling replay for both arms and all seeds. Preserve flag-off snapshots, logits, cursor and training parity against clean Phase 71 and v3.15.0 using the inherited parity fixtures. Retain failures and report the engineering, CPU gate and deployment verdicts separately.

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/phase77_local_byte_shell_gate.py \
  --parent /path/to/phase71 --release /path/to/v3.15.0 --out /external/phase77.json
```

## Dense cache fixture correction

The initial frozen attempt stopped before held-out scoring when the dense reference tried to construct a native decode cache with its FFN gating interface disabled. The corrected runner enables that interface for the dense cache reference with the default fully open threshold. Arm A, Arm B, parameter counts, data, timing protocol and thresholds retain their frozen values. The interrupted timing observations remain available as run evidence and are excluded from the final decision.
