# Phase 60 rolling stem cache qualification

The training options default to a disabled stem cut and a Byte-Rho fraction
of 1.0. Cached training requires a native untied readout, so it can freeze
the byte and position embeddings and the first N blocks while training the
upper stack and readout without adding parameters. A depth of nine freezes
indices 0–8. A source already in INT8 permits a direct exact frozen-weight
comparison after INT8 export.

The default cache holds per-position symmetric INT8 data with FP16 scales.
BF16 storage is selectable. Both codecs store reference losses in FP16 when
Byte-Rho is enabled. The unchanged warm-start model computes the reference
from the unrounded stem in the same pass. A bounded LRU evicts shards before
creating the next one. The cap counts logical bytes for data, scales and
manifests, including staged bundle files. When the whole cache fits, the
first pass builds it once. Rolling mode computes shards on demand and may
recompute evicted shards. A run retains shards until a verified snapshot
export, unless `--keep-stem-cache` is set. Cache snapshots are separate from
inference archives.

For each valid sequence, select ceil(topk × valid targets) by descending
current minus reference loss. Select ceil(anchor × valid targets) uniformly
from the complement, capped at the complement size. Weight each anchor by
the inverse inclusion probability and normalize by valid byte count. The
sample is seeded by training seed and planned microbatch index. Padding
and zero-weight positions carry no loss gradient. The optional rolling
P20 ablation stays off during qualification.

## Frozen offline engineering gate

Before scoring, commit the code, tests and this protocol. Run the three
native CLI arms for seeds 7201–7205. Use the same synthetic 32-wide,
three-layer, context-16 INT8 source and disjoint raw-byte corpora. Use one
epoch, two updates and batch size two on CPU BF16. Arm A trains the full
model, B caches the first two blocks, and C adds Byte-Rho .30/.05. Use
AdamW, WSD and EMA .98 throughout. Require native restore, exact INT8
repack, 100 prefix probes at 0.0 per arm, zero donor calls, no parameter
growth, and exact frozen-weight parity for B and C. Compare release CLI
and flag-off training artifacts with PYTHONHASHSEED held at zero and
timing and Git fields normalized. Run the bare offline suite on the final
audit commit. Unit tests independently exercise resume, cap, codec-matched
parity and cleanup.

Measure unrounded full-forward logit differences independently from
codec-matched equivalence. Record any miss against 0.01 for INT8 or 0.00001
for BF16. Finite-precision activation compression is lossy, and its error
relative to an unrounded boundary depends on the model.

## Live gate

```text
python benchmarks/phase60_cssb_byterho_gate.py --device cpu --release /path/to/v3.15.0 --out /path/to/new-cpu-run
python benchmarks/phase60_cssb_byterho_gate.py --device cuda --manifest /path/to/live-inputs.json --out /path/to/new-gpu-run
```

The live manifest has exactly two top-level keys, `specialist` and
`generalist`. Each contains `base`, `fit`, `held`, `fw128` and `ladder`
objects with `path` (resolved relative to the manifest) and full `sha256`,
plus positive integer `epochs`, `steps` (per epoch), `batch` and
`eval_blocks`. Pin those budgets and inputs before scoring. Use native
1024×16, context-512 untied INT8 warm starts and native BF16 on the 12 GiB
RTX 5070 Ti. Run A (full), B (cached nine-block stem), C (B plus Byte-Rho).
Use AdamW, WSD, EMA .98 and the same seeds, batch ordering and update
budget. Validation uses full-window BPB.

Measure elapsed subprocess time for each native training slice, including
cache work, checkpointing and final native cold validation/export. Evaluate
the EMA epoch checkpoints outside that training clock. Use the first C
checkpoint at or below A's final BPB for time-to-target, and the latest
C checkpoint inside A's clock budget for the equal-wall comparison. Do
not interpolate. Compare the latter INT8 checkpoint to the initial model
on fw128 BPB and to A's final INT8 model on greedy ladder pass fraction.
For each domain require 4/5 seeds to meet all bars together: C time ratio
at most .45, strictly lower equal-wall held BPB, anchor drift at most
+.01 BPB and no greedy ladder regression. Retain exact per-arm evidence.
