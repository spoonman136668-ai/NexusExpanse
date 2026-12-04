# Phase 67: boundary-only differential attention CPU preregistration

Freeze this document, the runner, corpus manifest, implementation and tests in a clean commit **before any scored seed is run**. Record that SHA-40 in the intent and receipt. Preserve the first complete five-seed outcome, including negative/mixed results; no seed substitution, outcome-driven tuning or timing reruns. This is a synthetic CPU development gate, not a production release or GPU/five-pillar qualification.

## Pre-phase anti-drift checklist and custody

1. Reuse the deterministic Phase 65 raw-byte corpus: FIT/CHECK are exactly 40% prose, 25% multilingual code, 20% non-math instruction and 15% math by actual UTF-8 bytes. Score domains independently. Verify zero shared 32-byte windows between all 28 distinct stream pairs; freeze SHA-256s in `PHASE67_CORPUS_MANIFEST.json`. No external anchor, eval ladder or LiveBench pack is supplied or consumed, so external leakage qualification and independent fw128/fw192 anchor qualification are not claimed.
2. Only raw byte IDs 0..255, no tokenizer or donor. Reuse every original Q/K/V and output projection, head count, head dimension and KV tensor shape. Add four shared half-head lambda vectors and one [heads, head_dim] RMS weight per upper layer. No routing ceiling or dense parameter bloat. The owner requests CPU execution; RTX 5070 Ti BF16/INT8 performance/VRAM remains unqualified.
3. Branch directly from `54c243dfbffe9a9f3efff72e38706d9640ffb7b0` into `dev/v3.16-phase67-diff-attention`, with a separate worktree. Preserve all prior receipts and audit branches. Run the full bare offline suite including epistemic, abstention, firewall and Harbor-Bridge checks, exact prefix/replay checks and controlled flag-off comparisons.
4. Freeze arms, corpus hashes, five seeds, budgets, metrics and thresholds here before scored compute.
5. Bind source/tree and protocol/runner/manifest/snapshot SHA-256s. Keep live artifacts outside the checkout, delete completed temporary training runs/stem caches after verified export, and commit an immutable receipt copy. Separate ENGINEERING, SCIENTIFIC/GATE and DEPLOYMENT. Do not modify main, tags or other dev branches. No promotion on this synthetic gate alone.

## Architecture and conventions

Only layers `boundary_upper_start .. L-1` receive differential attention, opt-in with `--diff-attn-upper` (default false). Lower layers and all flag-off state/operations retain Phase 65 semantics. No extra K/V projections or duplicate cached keys/values are introduced.

Split each original Q and K head into Q1/Q2 and K1/K2 halves of dimension d_h/2, keeping V at d_h. Apply independent interleaved RoPE to each half, with base 10000 and **absolute raw-byte positions** (not compressed boundary ranks), before storing K. Require d_h divisible by four. RoPE frequencies/angles are computed on demand without persistent buffers or additional cache slots. Existing learned byte-position embeddings and Phase 65 rolling history remain unchanged.

Use `lambda = exp(dot(lambda_q1,lambda_k1)) - exp(dot(lambda_q2,lambda_k2)) + lambda_init`, with four vectors of length d_h/2 shared across heads within each upper layer, initialized independently N(0,0.1). `lambda_init = 0.8 - 0.6*exp(-0.3*layer_idx)` uses the **absolute zero-based backbone layer index**. Calculate both softmax attention branches with scale 1/sqrt(d_h/2), subtract their V contexts, then apply independent per-head RMS normalization (epsilon 1e-5, learned [heads,d_h] gains initialized to one), and scale by 1-lambda_init before the original output projection. FP32 accumulation is used for lambda and RMS arithmetic; CPU fallback never casts to FP16.

Snapshots serialize `diff_attn_upper=true` only when enabled; lambda vectors remain FP32 and RMS weights use the existing matrix INT8 codec. The disabled path adds no serialized keys/tensors. Streaming, full evaluation prefill and both cache options share the same per-byte kernels and preserve absolute RoPE positions in live cursor replay.

## Frozen experiment

- Seeds: **7901, 7902, 7903, 7904, 7905**. One CPU thread, deterministic PyTorch, `PYTHONHASHSEED=0`. No concurrent test/training jobs during timing.
- Arm A: Phase 65 boundary compute, diff OFF. Arm B: identical shared initial tensors, diff ON. Both have dim64, four layers, four heads (d_h=16), FFN multiplier2, boundary upper start2, structural boundaries, stride cap16, learned boundary gate initialized to0.5, positional table256, dropout0, disabled FFN skipping and SDPA. Only upper differential lambda/RMS parameters differ; require <=1% parameter overhead and exactly identical allocated KV bytes/shapes for the same stream.
- 64 AdamW updates at LR0.003, with 64 input/target bytes per sequence. Each batch contains 8 prose,5 code,4 instruction,3 math windows, with identical offsets/targets across arms. Generator: `random.Random('phase67-batches:{seed}')`. Precompute data outside timing. Alternate arm order by seed. Warm each arm with two disposable updates, then initialize fresh models/optimizers for all measured updates.
- Time gradient clearing, forward, cross-entropy backward and optimizer step with `perf_counter_ns`, retaining all step durations. Include all enabled-path overhead. Ratio is total B duration/A duration for 64 updates. Evaluation, diagnostics and snapshot verification are outside the timer.
- Equal-step evaluation uses 64 updates each. Equal-wall budget is the smaller measured total training duration; choose each arm's largest completed update prefix within that budget. Replay its deterministic update prefix on a fresh model if necessary. The replay is outside the timer and may not alter the recorded times or budget. Score the entire CHECK corpus at both budgets, each next-byte target once, in aligned 64-target windows; only the final short window is padded and padded targets are excluded. Report byte-weighted aggregate and four domain BPBs and deltas for both budgets, wall budget, completed update counts and elapsed durations.
- INT8/activation diagnostics use **equal-step models only**, and the identical first256 CHECK bytes per domain. Record maximum absolute upper attention context and projected-output activations across every upper layer/boundary. For each vector, define outliers as `abs(x) > 6*sqrt(mean(x^2)+1e-12)`; pool element/outlier counts and report ratio separately for context and projected output. These common measurement sites are the input/output of the original upper output projection, so both arms are measured consistently. Report FP32-vs-restored-INT8 raw-logit MAE/MSE per domain and pooled across all logits. Diagnostics are descriptive: no post-hoc outlier/quantization pass threshold.
- For KV footprint, stream the first256 CHECK bytes of each domain and compare actual resident cache tensor shapes and bytes, including carried hidden state. Report upper boundary density. This measures persistent cache allocation, not process peak memory or transient kernel scratch space.

## Frozen pass criteria

1. **Equal-step BPB:** aggregate B-A strictly <0, and prose/code/instruction deltas each <=0, on at least4/5 seeds.
2. **Equal-wall BPB:** the same protected-domain and strict aggregate conditions on at least4/5 seeds. Counts are separate, as specified by the owner; no requirement is added that the winning seed subsets coincide.
3. **Speed:** step-time ratio <=1.10 on at least4/5 seeds.
4. **Engineering:** all five seeds have identical KV shapes/bytes, parameter overhead <=1%, exact raw FP32 and INT8 prefill/standard/Fast-KV logits on all256 byte values plus32 more bytes (crossing history eviction), exact INT8 repacks and live cursor continuation, and CLI verify PASS. `donor_forward_calls==0` throughout. Run all100 legacy prefix probes and all100 boundary probes with diff OFF and ON at exactly0.0, including position/history eviction. Compare explicit diff-OFF boundary logits/FP32/INT8 snapshots and training outputs against Phase65; compare default runtime CLI/snapshot/training outputs byte-for-byte against v3.15.0 (`cfd3308d988a2901ef4f95a454d0f6ab42f8439c`). Bare offline `pytest -q` must pass with zero failures, skips or warnings. Bind its source SHA/log hash in the final receipt. Receipt-only/documentation commits may follow the tested source; verify runtime, benchmark and test tree objects remain unchanged. Do not repeat a passed full suite solely for an evidence/documentation commit.

All scientific counts, engineering checks and descriptive outlier/INT8 metrics must be reported regardless of outcome. Passing this gate alone does not qualify GPU speed, real-world generalist improvement, external anchor stability or production deployment. No Mind-Palace runtime dependency is permitted; the owner-authorized external #415 feedback proposal follows only after push and remote SHA verification.

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/phase67_diff_attention_gate.py \
  --base /path/to/clean-phase65 --release /path/to/clean-v315 --out /external/new-phase67.json
pytest -q
```
