# Phase 142 — preregistration and falsification contract

**Scope:** standalone reference only; no Nexus runtime, main, training checkpoint, or deployment changes. Repository contract inspected at `dev/prototypes` commit `808d2819eb541f10d0040ef7a8bda1dbf2bd8208`. No production experiment authorized or consumed. This document freezes the synthetic smoke design before local execution; production qualification requires a committed, immutable preregistration with actual corpus/checkpoint hashes before compute.

## Design and limits

For bias-free partial-RoPE MHA with H heads, head width D, and rotary width R per head, split K into nonrotary and rotary rows. Joint matrix J = stack(K_content, V). Compute truncated SVD J ≈ U_r S_r V_r^T; down = sqrt(S_r) V_r^T, up = U_r sqrt(S_r). Copy Q, O and the original rotary K weights; preserve rotary convention and positions. The adapter deliberately rejects foreign MHA classes; do not silently convert a full-RoPE checkpoint or change its rotary frequency basis. A source with full-head RoPE needs a separate validated migration/calibration method. The source is not mutated. During healing freeze Q, O and rotary projection in all arms (including MHA); train the KV content/value path only in MLA; MHA K gradients are restricted to nonrotary rows. No donor model is called; the trained baseline is a local source of weights and control, not a teacher.

Cache bytes at identical dtype, batch and length: MHA = B*T*2*d_model*element_size; MLA = B*T*(rank + H*R)*element_size. Compression >=4 iff rank+H*R <= d_model/2. For d_model=1024, H=16, R=8: rank128 -> 8.00x, rank256 -> 5.33x. For FP16 this is 4096 vs 512 or 768 bytes per token per compressed layer. cut=4 savings compose only for the cache portion actually affected; count stem, unconverted layers, metadata and allocator separately. A cache ratio is not a VRAM or speed ratio.

Queries are projected into latent space with U_K; attention-weighted latents are expanded by U_V only after pooling. No full history K/V expansion. Reference uses per-position causal reductions and repeated concatenation for append; whole-sequence autograd supported, but not a fused parallel kernel or production paged cache. Expect Python overhead; do not claim speed. Exact original rotary weights are preserved at conversion, not exact original MHA outputs after truncation. Snapshot format is standalone symmetric INT8 plus FP32 scales, not Nexus native export. Float restoration is lossy; exact packed tensor/scale round-trip is the contract.

## Frozen local synthetic engineering comparison

Seeds 11, 23, 37, 41, 53; CPU float32, one thread; d_model=32, H=2, R=2, rank=12 (4x). Raw byte IDs 0..255, generated from six non-math ASCII alphabets with deterministic repeating/conditional patterns. Independent train/held-out random streams (not a claim of realistic corpus or generalization). Train standard MHA byte predictor 48 AdamW steps, batch 4, sequence 16; clone trained state; heal MHA, SVD and random-factor MLA for 24 identical batches, lr=0.003; shared embedding/head frozen during healing. Random MLA copies Q/O/rotary and randomizes only low-rank factors. Evaluate initial and steps 8/16/24 on same held-out bytes. Report per seed per arm BPB and first healing step reaching pre-heal MHA BPB +0.01 (or not reached). No assertion of SVD winning; preserve unfavorable outcomes. Require all finite, actual >=4x cache, source untouched. Test thresholds for parity fixed at exact zero for 100 prefix probes and <=1e-5 for streaming, full-rank conversion <=1e-5, and exact flag-off and INT8 packed/repack parity. Synthetic fixture has zero designated math bytes. This comparison does not satisfy production checkpoint, fw128, six-domain, throughput or generalization gates.

## Production gate (UNEXECUTED)

Pin accepted source checkpoint, branch/tree, native attention/rotary/cache interface, cut=4 configuration, hardware/driver/PyTorch, dtype, prompt lengths, batch, decode strategy, and full regression suite. Freeze rank and rotary width before scored evaluation; no post-result tuning. Record five seeds, immutable train/validation/test/anchor and excluded benchmark SHA-256 manifests; enforce zero common 32-byte windows across streams and exclusions. Actual UTF-8 math bytes / total training bytes <=0.15, fail before compute. Match data order, optimizer schedule, trainable scope, steps and bytes across MHA continuation, SVD-init MLA and random-init MLA; report compute/time/parameters. Compare unhealed and healed arms, identical healing budget, held-out domains independently. Fixed maximum healing budget and stopping rule must be bound in production preregistration; use the final budget checkpoint, never best-of-test. Include no-heal and full-rank controls. No external teacher execution.

| Gate | Frozen threshold |
|---|---|
| Cache | >=4.0x measured persistent KV tensor bytes vs same cut=4 MHA, every seed and declared length; include rope and any other retained state |
| Prefix | exact 0.0 max logit delta across 100 probes each seed, suffix mutation and prefix truncation; native benchmark also required |
| Streaming | max abs logit delta <=1e-5 in declared dtype; greedy bytes exact, cache resets and chunking |
| Flag off / INT8 | exact native baseline bytes; native snapshot verify/generate/Fast-KV/specialist-bank replay and repack |
| Anchor | fw128 delta <=+0.01 BPB vs warm-start accepted snapshot, all 5 seeds; fw192 and prior safety suites no regression |
| Six domains | prose/world knowledge, science, multi-language code, non-math instructions, verbal reasoning, math/formal logic: each candidate BPB <= matched healed MHA +0.01, and prose/code/non-math instruction <= matched MHA (strict no regression) in all seeds |
| Init benefit | SVD initial BPB better than random in >=4/5 seeds and median final BPB <= random; report steps to matched quality and failures |
| Throughput | >=0.90x matched MHA median incremental bytes/s per seed on RTX 5070 Ti, same batch/context/output length, warm-up + synchronized repeats; report peak VRAM and p95 latency separately |
| Math share | <=15% by actual UTF-8 training bytes |
| Safety / regression | full final native offline regression incl epistemic calibration, abstention, tool firewall, Harbor-Bridge; owner-approved hardware qualification |

Any failed hard gate falsifies promotion at the tested geometry; any missing receipt is UNVERIFIED, not PASS. Preserve all seeds, negative controls, hashes, raw timing and evidence outside checkout. Do not deploy or merge. Separate ENGINEERING / SCIENTIFIC / DEPLOYMENT verdicts. Native full-RoPE incompatibility or throughput failure warrants a new preregistered design, not retroactive threshold changes.

## Local execution receipt (not production qualification)

Python/PyTorch CPU 2.10.0+cpu, pytest 9.0.2, one CPU thread. Final standalone run: **17 passed in 9.00 s**. Includes two additional width-1024 cache probes (rank 128/256): MHA 24,576 bytes for 3 positions; MLA 3,072/4,608 bytes respectively, 8.00x/5.33x, FP32; exact rotary key cache parity. The reference 32-wide comparison measured exactly 4x. Prefix probes test attention output, not native Nexus logits. No native INT8/throughput or safety regression run. No external donor code exists in this reference.

| Seed | MHA initial / final | SVD initial / final | Random initial / final | SVD first measured step to warm-start MHA +0.01 | Random step |
|---|---|---|---|---:|---|
| 11 | 5.1070 / 4.9350 | 5.1713 / 4.9914 | 6.6182 / 5.8517 | 8 | not reached |
| 23 | 4.7062 / 4.5845 | 4.7629 / 4.6318 | 6.4629 / 5.4351 | 8 | not reached |
| 37 | 5.0090 / 4.8763 | 5.0682 / 4.9254 | 6.7535 / 5.7661 | 8 | not reached |
| 41 | 4.7968 / 4.6645 | 4.8509 / 4.7034 | 6.3250 / 5.3279 | 16 | not reached |
| 53 | 4.8677 / 4.6982 | 4.9323 / 4.7283 | 6.5288 / 5.6203 | 8 | not reached |
| Mean | 4.8973 / 4.7517 | 4.9571 / 4.7961 | 6.5377 / 5.6002 | — | — |

SVD final BPB beats random by 14.36% (mean); however SVD loses to matched healed MHA by +0.04437 BPB on average, and by >0.01 in every seed. The warm-start recovery target is not a matched-control parity gate. The synthetic held-out generator shares the same elementary pattern family as training, so neither transfer nor actual six-domain quality is demonstrated. Do not promote. Exact native source compatibility and GPU performance remain open.

Run: `cd prototypes/phase142_mha2mla_svd_kv && python -m pytest -q -s`. Engineering PASS (standalone); scientific native UNVERIFIED, synthetic matched-control quality gap observed; deployment NOT EXECUTED.
