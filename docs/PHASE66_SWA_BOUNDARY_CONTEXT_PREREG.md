# Phase 66: sink/window lower stem with global boundary upper layers

Freeze this protocol, runner, corpus manifest and implementation in a clean commit before scoring. The receipt must identify that exact SHA-40. Preserve the first measured five-seed result, including failure; no outcome-driven tuning, reruns or seed substitutions. This is an offline synthetic CPU development gate, not a production promotion or GPU qualification.

## Pre-phase anti-drift checklist

1. Generalist alignment: FIT and CHECK are 40% prose, 25% multilingual code, 20% non-math instruction and exactly 15% math by UTF-8 bytes. Score each domain independently. Verify zero shared 32-byte windows between every distinct stream. The deterministic Phase 65 corpus uses disjoint FIT/CHECK word pools. Freeze its hashes in `PHASE66_CORPUS_MANIFEST.json`. No external anchor, eval ladder pack or LiveBench pack is supplied or consumed: external-pack leakage and independent anchor qualification are not claimed.
2. Hardware/bloat: only byte IDs 0..255, zero tokenizer, no donor execution, no new learned tensors or routing ceiling. The owner requests a CPU gate; RTX 5070 Ti BF16/INT8 capacity and speed remain unqualified.
3. Baseline/regression: direct branch ancestry starts at `54c243dfbffe9a9f3efff72e38706d9640ffb7b0`. Preserve prior evidence. Run bare offline `pytest -q`, including existing epistemic, abstention, firewall and Harbor-Bridge suites; prefix, snapshot and flag-off checks below. No new fw128/fw192 anchor training is performed.
4. Preregistration: five seeds, fixed arms, data hashes, budgets and thresholds are committed here before scored compute.
5. Provenance: bind commit/tree, protocol/runner/manifest SHA-256s, software version and all exported snapshot SHA-256s. Write scored receipts and exports outside the checkout, then commit an immutable receipt copy. Separate ENGINEERING, SCIENTIFIC/GATE and DEPLOYMENT verdicts. Never modify main, tags or another audit branch.

## Fixed experiment

- Seeds: **7801, 7802, 7803, 7804, 7805**, one CPU thread, deterministic PyTorch, `PYTHONHASHSEED=0`.
- Both arms: 64 channels, 4 layers, 4 heads, Monarch FFNs with multiplier 2, disabled FFN skipping, dropout 0, SDPA, boundary upper start 2, structural boundary mode, stride cap 16, learned boundary gate initialized at 0.5, learned positional table of length **T=256**. All shared starting tensors are identical for the same seed.
- Arm A: Phase 65 boundary compute with full lower attention, `lower_swa_window=0`. Arm B: **W=64, S=4**, pinned initial sinks and causal local window, with global upper boundary attention. Both train and evaluate at **T=4W**, actively evicting lower entries. Scoring uses the exact streaming evaluation path.
- 64 AdamW updates at learning rate 0.003, equal updates and identical input/target batches. Batch: 8 prose, 5 code, 4 instruction, 3 math windows, each 256 input bytes and 256 targets. The deterministic offset generator is `random.Random('phase66-batches:{seed}')`. Precompute batches outside the timer. Alternate arm order by seed; give each arm two disposable warmup updates and then initialize fresh weights/optimizer for the measured run.
- Time gradient clearing, forward, cross-entropy backward and optimizer update with `perf_counter_ns`; retain every step duration. Ratio is total candidate duration / control duration over all 64 steps. Do not subtract mask construction or other enabled-path costs. No concurrent test or scoring jobs during timing. Evaluation and verification are outside the timer.
- Score every CHECK next-byte target once in aligned 256-target windows; pad only the final incomplete input and exclude padded targets from loss. Report byte-weighted aggregate BPB and all four per-domain BPBs and deltas. Context length does not by itself establish successful distant recall: this synthetic BPB gate measures stability over extended contexts, not a controlled long-distance recall task.
- For each domain, separately stream its first 256 bytes through each arm. At every byte record maximum allocated lower slots and lower KV bytes; report final upper slots per layer, worst-domain and pooled upper/T ratios, and peak lower-KV reduction %. This measures actual allocated KV storage, not total training activation memory.

## Frozen thresholds (all required)

- Every seed/domain: maximum lower slots per layer <= **68**, upper slots per layer / T <= **0.40**.
- At least 4/5 seeds: aggregate BPB delta <= **+0.02** and prose/code/instruction deltas each <= **0.0**. The zero protected-domain threshold implements AGENTS.md's stricter anti-drift contract; there is no post-hoc definition of “severe”.
- At least 4/5 seeds: step-time ratio <= **1.00**. Require at least 4/5 seeds to satisfy the combined scientific criteria as well; report separate accuracy and speed counts.
- Engineering on every seed: raw FP32 prefill / standard / Fast-KV logits at exactly **0.0** difference on all 256 byte IDs; INT8 export, CLI verify, exact repack and standard/Fast-KV replay at exactly **0.0**, including live snapshots immediately before/at/after sink-window eviction and after full reader-history eviction. Record `donor_forward_calls == 0`.
- Run all 100 legacy prefix probes, all 100 boundary flag-off probes (including position-ring eviction), and all 100 enabled probes at W=64/S=4/T=256 (including lower eviction and position wrap) at **0.0**, no failed probes. Independent unit tests check the mask and compare evicted lower outputs against an unbounded selected-key reference.
- Byte-identical explicit flag-off boundary logits, FP32 and INT8 snapshots against `54c243df`; default runtime CLI/snapshot/training parity against `v3.15.0` (`cfd3308d988a2901ef4f95a454d0f6ab42f8439c`). Omit SWA config keys entirely when disabled. Full offline **bare `pytest -q` must pass with zero failures, skips or warnings** on clean frozen and final receipt commits; attach log hashes and counts to the final receipt.

## Runtime and limits

Enabled lower attention admits only `{0..S-1} union {max(0,t-W+1)..t}`, intersected with `<=t`. Sink/window overlaps are stored once. The chronological cache has at most S+W slots; upper entries remain global across lower evictions, including streaming past the configured context. Learned position embeddings support configured contexts 2048 and 4096; streaming beyond the table wraps positions, as in Phase 65. Upper storage grows with observed boundaries and the existing whole-snapshot size budget still applies; no unbounded-context quality claim is made. Flag-off Phase 65 rolling semantics remain unchanged. Standard and Fast-KV intentionally use the same exact boundary streaming implementation.

Run from the clean frozen checkout:

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/phase66_swa_boundary_context_gate.py \
  --base /path/to/clean-phase65 --release /path/to/clean-v315 --out /external/new-phase66.json
pytest -q
```

A fail is retained and deployment remains NOT_PROMOTED. The owner-authorized Mind-Palace #415 comment follows only after the final branch push and remote SHA verification, with SHA-pinned source refs and unverified/review-pending status. Mind-Palace has no runtime dependency.
