# Phase 79 dead-connection recycling CPU development gate

Freeze the source and this protocol as a clean direct child of Phase 71 `f2be574d721b4e677d3d2fe2eeaa585c3e0ef032` before scoring. This synthetic CPU comparison is distinct from real fw128/fw192, five-pillar promotion and GPU qualification.

## Fixed arms and data

- Seeds 9101 through 9105 each start with native cut-4, six-layer width-64 Monarch attention and a 48-wide lower stem. Pretrain a matched base for 64 AdamW updates at LR 0.003 and decay 0.01. Use nine 48-target raw-byte windows per update, six prose and three instruction. Both adaptation arms restore that same base INT8 archive and use the same sampled windows, clipping and optimizer hyperparameters.
- Adapt for 64 equal steps with 17 code and three math windows per step. Both raw window sizes are 49 bytes, so the sampled math share is exactly 15%. Use Phase 65 FIT/CHECK-derived streams with the frozen digests below. The salience pass uses the independent 1,536-byte prose/instruction stream. The gate checks exact pairwise 32-byte window intersections across all nine streams. Standard external benchmark packs are audited when present and recorded as missing otherwise.
- Control fine-tunes without a mask. Recycling uses fraction 0.35 with no reinitialization. Use mean next-byte anchor NLL in FP32, rank each physical upper matrix by `abs(weight * anchor gradient)`, and select the lowest floor of the fraction. Ties follow the flat native coordinate order. Q/K/V and Monarch factor groups each rank independently. Freeze biases, norms, embeddings, readout, lower layers and all other coordinates. Dense snapshots use the upper half. The production trainer can zero selected coordinates when explicitly requested.
- The training-only AdamW updates compact selected vectors. Masked model gradients feed those vectors, and each step scatters only into selected coordinates. The source snapshot, anchor digest and reconstructed mask fingerprint bind resume. Byte windows from structured math inputs are capped in the native trainer. Raw single streams use the caller's pre-audited byte mix. Opt-in exports use the existing INT8 codec.

## Frozen measurements and thresholds

- Score the exported INT8 models on independent held-out prose/instruction and code/math streams, and report each domain. Old-domain drift is adapted minus base BPB. New-domain improvement is base minus adapted BPB. At least four seeds must reduce positive control forgetting by at least 40%, or stay within +0.01 BPB, and capture at least 75% of a strictly positive control improvement. When the combined held-out BPB improves against control, require zero code, prose and instruction BPB regression for that seed.
- All five seeds must show exactly 0.0 locked-coordinate FP32 drift and preserve every non-target parameter. Verify native INT8 export, byte-exact repack, BoundaryKVCache and Fast-KV replay. Report any dequantized difference caused by the standard INT8 scales separately from the FP32 lock check. Native parameter count and cache allocation must match control.
- Report AdamW step times and preparation time separately. Warm each arm for two discarded steps, alternate arm order by seed, measure 64 fresh updates per arm with single-threaded CPU libraries, and finish all timing before other scoring or regression processes. Adaptation mean step time must be at most 1.15 times control on at least four seeds.
- Require a clean `pytest -q` pass with zero warnings, zero donor forwards, all 100 probes at 0.0 for dense, ordinary boundary, narrow boundary and affected INT8 snapshots, and flag-off snapshot, cursor and training parity against Phase 71 and v3.15.0. Preserve negative outcomes as measured.

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/phase79_dead_wire_recycling_gate.py \
  --parent /path/to/phase71 --release /path/to/v3.15.0 --out /external/phase79.json
```

## Frozen raw-byte streams

```json
{
  "old_fit/prose": {
    "bytes": 40960,
    "sha256": "d04cb66e0021c49e9f77929415d81cc1a9c5e0878f231d5d1ed3f795452b1364"
  },
  "old_fit/instruction": {
    "bytes": 20480,
    "sha256": "b86f0d7c4b185bf8012e1f9992f8f152d46666a7a332962c8de4267fa45c391c"
  },
  "new_fit/code": {
    "bytes": 25600,
    "sha256": "e170ba7f3eb430a291b25a019bd43ea30fa34df2aab0bfd9390ef722118dde31"
  },
  "new_fit/math": {
    "bytes": 4517,
    "sha256": "958adb90986136d9fdcfbd37197e101982850577d78477cb9860eca8da885281"
  },
  "old_check/prose": {
    "bytes": 1280,
    "sha256": "9d6f2e0e63c5c48174bacd3ea4abaf562b0d29796c759fab08a61d45ba1acc13"
  },
  "old_check/instruction": {
    "bytes": 640,
    "sha256": "77c50f4bb908c5f083c62b61627c1142e6b2aff98b7b00a73aa16e67ef7c5091"
  },
  "new_check/code": {
    "bytes": 1600,
    "sha256": "ce363b3803927ba0d28bcb738e845fcf53583b35192fb5bb4299cd615da086bd"
  },
  "new_check/math": {
    "bytes": 280,
    "sha256": "ae9e7c8dd66d71c8dd3cfd08e421e2e82b89024f5e67a92931b864f3220b79dd"
  },
  "salience_anchor": {
    "bytes": 1536,
    "sha256": "0d349a1bd6f0a2e481559b6c626fcacc7c43bfb649f17de02b21987696b2e236"
  }
}
```

## Replay runner correction

The first frozen attempt finished timing but stopped before producing a matched held-out result. The inherited Phase 71 proof helper requires a native model and an output directory. The corrected caller passes both and requires the helper's verified INT8 digest to match the scored archive. The arms, fixtures, cadence and thresholds retain their original values. The interrupted timing observations are preserved outside the comparison.
