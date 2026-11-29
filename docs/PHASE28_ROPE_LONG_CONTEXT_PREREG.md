# Phase 28 RoPE and length extrapolation DEV preregistration

Base `f88539bca8d464c74ef841f0c03b4335724c0eca`. Freeze this protocol, the implementation, offline tests and `benchmarks/phase28_rope_long_context.py` in the first Phase 28 commit. Run the scorer once on that clean commit with a fresh output outside the checkout. Publish the source-bound result in a second commit. Keep any failed or invalid outcome.

## Engineering

- Run 100 seeded FP32 CPU probes at trained context 32 and evaluation lengths 32, 64 and 128. Alternate manual and SDPA attention across seeds. Compare logits and hidden states for an isolated half-prefix and for identical prefixes with different suffixes. Every maximum absolute difference must be exactly `0.0`. Run the existing 100-seed prefix probe separately on the final commit.
- On a width-32, two-layer attention fixture trained for context 256, compare independent full forward logits, scalar KV decoding and four batched candidate lanes. Check positions on both sides of 256 and through 1,024, then check the rolling-window boundary. Every maximum absolute difference must be `0.0`.
- Compare a two-epoch CPU training run against two one-epoch invocations using a local RoPE fixture. Require the same epoch checkpoint hashes and neural states, `cold_equal: true` in both receipts, and identical INT8 exports. Require exact state and `0.0` across all parity and round-trip checks. Exercise FP32 and FP16 snapshot restore in unit tests as well.
- Require zero donor forwards and a bare offline pytest run with zero failures, skips and warnings on the final commit. The engineering result in the scorer covers its own fixtures. Live CUDA timing and peak memory are outside qualification.

## Scientific DEV comparison

Seeds are 3901–3905. Each seed trains a width-32, two-layer, four-head dense attention model with an untied readout, context 256, FP32 SDPA and zero dropout. Both arms start with identical shared tensors. The learned arm also has its seeded absolute position table. Train both arms for 80 AdamW updates, four records per update, learning rate 0.003, default AdamW betas, weight decay 0.01 and gradient clipping at 1.0. Use exactly the same seeded batches. Fit with RoPE base 10,000 and scale 1.0.

The three synthetic byte domains are prose, code and tabular data. Each record starts with a balanced four-class cue, contains independently seeded same-domain filler, and ends with a fixed-width response whose label comes from the cue. FIT contains 32 records per domain. CHECK contains four records per domain at each length. CHECK seeds are independent of FIT. Check exact record and 32-byte FIT/CHECK disjointness for the scored fixtures. Score all transitions in the last 32 target bytes of each CHECK record using pooled FP64 bits per byte. Report per-domain BPB as well. Use the same CHECK bytes for the two models at each length.

At context 256 both arms see the full permitted prefix. At 512 and 1,024 the learned model scores each target with a rolling 256-byte suffix rebased to position zero. RoPE sees the full permitted prefix at scale 2 and 4 respectively, using the frozen NTK base formula. No fitting uses long CHECK records. The cue control replaces only the early cue with the next class cyclically and scores the original target. Report the ablated BPB and its difference from the correct-cue BPB. This tests whether access to the cue explains any gain.

- Count a length win when RoPE reduces pooled BPB by at least 0.01 relative to the learned model on that seed. Require mean context-256 RoPE BPB within +0.10 of learned for noninferiority.
- **PASS** requires noninferiority, at least 4/5 wins at both extrapolated lengths, and a mean cue-control penalty of at least 0.01 BPB at each extrapolated length.
- **MIXED** requires noninferiority and at least 3/5 wins at one extrapolated length if the PASS bar is missed.
- **FAIL** otherwise. Report exact per-seed scores, differences, and any failed criterion. This synthetic CPU comparison leaves official LiveBench accuracy, independent scientific qualification and large GPU runs open.
