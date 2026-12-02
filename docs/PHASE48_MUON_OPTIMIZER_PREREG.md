# Phase 48 CPU qualification

Freeze the code, tests, and this protocol on `dev/v3.10-phase48-muon-optimizer` before scoring seeds 6001–6005. The flag-off comparator is annotated `v3.9.0` commit `c22f7a4f4aa9e592ad00a341ad8a046df7205f56`. Run `benchmarks/phase48_muon_optimizer.py` from the clean frozen commit with that clean comparator worktree. Commit the resulting receipt as `evidence/phase48-muon-optimizer-dev-001.json`.

## Optimizer

The default `--optimizer adamw` uses the existing AdamW optimizer, checkpoint format, and provenance fields. `--optimizer muon` assigns hidden 2D linear matrices to Muon, including packed attention projections and dense FFN weights. Embeddings, the readout, vectors, and higher-dimensional Monarch factors stay on AdamW. Muon uses FP32 momentum and five FP32 quintic Newton–Schulz iterations with coefficients `(3.4445, -4.7750, 2.0315)`. The default Muon rate is 0.02 with 0.95 Nesterov momentum. The update scales by `sqrt(max(1, rows / cols))` and applies decoupled weight decay of 0.01. Cosine scheduling uses each optimizer's own base rate.

## Frozen experiment

Use one CPU thread and deterministic PyTorch algorithms. For each seed, generate byte corpora with the existing Phase 13 corpus generator and current split disjointness check. Both arms see the same shuffled math, code, and prose bytes from the same initialized two-layer dense-FFN byte transformer (width 32, context 32, four attention heads, untied readout). Train for 160 updates using one batch row per domain, FP32, no VICReg, AdamW base rate 0.003, and constant rates for both groups. Compute pooled held-out validation bits per byte (BPB) every 16 updates over up to 24 blocks per domain. The validation curve is read-only.

A seed qualifies when Muon's final BPB is strictly below AdamW's and either the final improvement is at least 0.02 BPB or Muon first meets AdamW's final BPB by step 128. The total bytes in optimizer-state tensors must also be strictly smaller. Count tensors for both Muon and its AdamW groups, including AdamW's step tensors. Require at least four qualifying seeds.

Use the midpoint model, optimizer, and RNG checkpoint to reproduce the continuation in both arms for every seed. Require identical loss traces and bit-exact final training checkpoints. Require bit-exact cold INT8 replay across all 256 observed byte values, zero donor forwards, 100 standalone prefix probes with maximum deviation 0.0, and a passing bare offline `pytest -q`. The suite also exercises real CLI resume with pruning, `--until-complete`, cosine scheduling, accumulation, activation checkpointing, VICReg, and INT8 export.

For release parity, compare the v3.9.0 CLI with the Phase 48 CLI's omitted and explicit AdamW options. Require identical training weights and epoch checkpoint, FP32 logits, INT8 snapshot, training stdout, ladder stdout, and ladder ledger with the reporting clock and ledger's Git commit held fixed. Report engineering and scientific verdicts independently. Phase 48 remains on its dev branch for audit.

## Corpus isolation amendment

The first frozen run at `b13696f02bf02240638786c0a7b393cda89f784c` completed seed 6001 with a BPB difference of −0.124360. It stopped before training seed 6002 because the Phase 13 generator's held-out code shared an exact 32-byte window with a training stream.

Before repeating the gate, apply the same deterministic rule to every seed and domain. Read each generated held-out stream in consecutive 64-byte chunks. Drop a chunk if adding it introduces any 32-byte window found in any training stream, including windows crossing retained chunk boundaries. Rerun the exact split check and require at least 24 full validation blocks per domain. Record bytes dropped and SHA-256 digests for the actual streams. The training streams, seeds, evaluation budget, optimizer, and thresholds follow the original protocol. Use the amended run for all five seed results.
