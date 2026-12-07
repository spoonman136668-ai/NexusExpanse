# Phase 92 — Offline byte distillation: proposed falsification contract

**Status:** standalone development fixture executed; NexusExpanse scientific gate NOT RUN / UNVERIFIED. This is a proposed preregistration, not authorization to train, export teacher data, deploy, or change the repository. Freeze the actual configuration, artifact hashes and owner-approved budget before accessing sealed outcomes. No teacher or donor forward calls are permitted in Nexus training or inference.

## 1. Hypothesis and competing explanations

H1: at equal student training exposure, a causally correct byte distribution from an offline teacher yields lower held-out hard-target bits per byte (BPB) than both ordinary CE and an optimized, matched label-smoothing control, without unacceptable familiar-window drift or inference changes. H0: any gain is explainable by generic regularization, sample selection, target leakage, or unequal training exposure; or there is no reproducible useful gain.

A BPE token is not a byte event. With prefix collisions, the probability of emitting a token's bytes is generally not the probability of selecting that token. The exact token-trie chain includes STOP and, for aliases, a token-ID selection factor. STOP is bookkeeping only, never a student output. For byte-stream targets, sum over every compatible token history, crossing token boundaries as needed. A teacher-forced ground-truth segmentation is not exact and must not be substituted. The provided exact enumerator is an exponential reference oracle, not a scalable production exporter. Missing histories, special/empty tokens, impossible observed bytes and state overflow fail closed. Define document start, BOS/EOS and conditioning on stream survival in the real exporter; no silent discarded mass. The prototype supports only nonempty byte-emitting token transitions, not EOS.

## 2. Preflight custody and controls

Before first use, pin in an immutable run manifest:

- Nexus repository commit, tree, baseline checkpoint SHA-256, parameter count, tokenizer-free 256-way output, accepted native train/eval entrypoints, build/toolchain/dependencies, hardware, runner, owner authority, existing test contracts and exact definition of fw128 (units, direction, aggregation, reference checkpoint and evaluator). Do not infer fw128 from its name. Missing canonical definition blocks the gate.
- Teacher revision/weights, exact token-ID-to-byte mapping hash, offline exporter code hash, source lineage, temperature convention, causal prefix protocol, special-token policy, teacher corpus contamination disclosures, export calls/time/cost and cache manifest SHA-256. Use actual byte decoder mappings including partial UTF-8 sequences; do not UTF-8 encode display strings. Separate exporter from Nexus environment; no teacher library, weights, endpoints or tokenizer in Nexus. Pin independently reviewed exporter evidence; a hash authenticates bytes relative to its pin, not causality or truth.
- Freeze disjoint TRAIN, DEV (hyperparameter selection), SEALED_TEST, FAMILIAR_128, and unfamiliar transfer splits; manifest and hashes for every stream. Independently audit source-family overlap, duplicates, all 32-byte windows and near-duplicate contamination, including assembled windows and the actual context supplied to the student. Any shared 32-byte window between training and held-out streams is a hard stop. Documents reset context. Check actual serialized training streams, not just nominal cache documents; avoid stitching arbitrary documents or windows. Teacher pretraining contamination remains a distinct risk; disclose and test with newly constructed holdouts where possible.
- Math share <=15% of actual loss-bearing training bytes (including repeated draws), not documents or batches, using frozen source/domain classification. The writer checks unique cached document bytes only; audit actual sampler exposure independently and enforce <=15% throughout the completed run. No domain relabeling or selective removal after scores. Cache all permitted arms' target positions identically, including any masked targets; exclude padding consistently. First-byte row is BOS-context only if student and teacher context match; otherwise do not train on that row. A row at offset j predicts data[j] from data[:j]; loss of a truncated student context against a full-history teacher is a different information condition and requires a separate protocol. Verify alignment and context parity, including UTF-8 partial bytes.
- Run mandatory full final regression on exact candidate SHA and all required native platforms before scientific first-use. Pin all initial weights, optimizer state or reset, data order, batch masks, context length, effective batch size, learning rate, precision, gradient accumulation, clipping, schedule and max steps. No altered model forward, tokenizer, KV layout or inference code. Verify flag-off bypasses cache opening, reads, transfers and KL entirely in the caller, not just in the loss module.

## 3. Arms and matched budgets

| Arm | Objective | Restrictions |
|---|---|---|
| A | Hard next-byte CE | Accepted native objective; fully trained common starting checkpoint; same continued-training schedule as other arms |
| B | PyTorch CE with uniform label smoothing | Strongest development-selected epsilon from matched entropy candidate plus fixed grid; no teacher-shaped targets in per-example loss |
| C | (1-alpha) CE + alpha T^2 KL(q_cache || p_student(T)) | K=8 primary; T=1; alpha development-selected; no online teacher |

Seeds: **11, 23, 37, 51, 79**; pair seeds across all arms, identical initialization and batch order within each seed. Primary proposed budget: 1,000 optimizer steps per arm per seed (15,000 total), exact effective batch and context length to be frozen by native preflight before first use. If the owner-approved budget cannot fit, revise preregistration BEFORE any first use; never shorten only a losing arm. Run all arms to the fixed step, no best-test-checkpoint selection. Record loss-bearing byte counts and exact optimizer step counts. Development selection uses a disjoint DEV split and equal four-candidate budgets for A/B/C (A may use four predeclared learning rates; alternatively freeze a common accepted LR and run four equivalent independent DEV replicates). Use same DEV exposure per candidate and a common seed set independent of sealed seeds. For C choose alpha from {0.1, 0.25, 0.5, 0.7}; for B use epsilon from {0.05, 0.15, 0.30, entropy-matched epsilon}. At T=1, match mean entropy of the effective teacher-hard mixture using TRAIN/DEV cache only; predefine alpha=0.5 for that candidate. Select minimum DEV hard-target BPB; ties choose smaller alpha/epsilon or smaller LR. If using LR search, freeze a shared LR selected by Arm A on DEV before B/C selection and account for these extra DEV runs explicitly (prefer frozen accepted common LR and matched four-candidate DEV budget). Freeze all chosen parameters before sealed runs. A receives no teacher-shaped per-example targets. Label smoothing hyperparameter may be based on aggregate teacher entropy only. K=16 is secondary, separately budgeted/preregistered; do not select K using sealed outcomes. T=1 avoids ambiguity over temperature applied to token versus byte distributions. A future T!=1 protocol must specify exact q_T and verify matching cache temperature; never pretend that exponentiating compressed top-K values recreates the dense distribution at another temperature.

Matched optimizer steps and bytes are primary. Measure training wall time, throughput, GPU allocated/reserved peak, CPU memory, disk I/O, and amortized offline teacher export cost. No claim of matched total compute unless measured. If Arm C is slower, also preregister a separately bounded equal-wall-time sensitivity comparison before sealed access; do not reuse scientific holdout for tuning. Do not call the intervention compute-efficient solely because no donor resides on the GPU.

## 4. Mandatory engineering gates (before scientific acceptance)

| Check | Acceptance |
|---|---|
| Exact trie | FP64 normalized distributions, tolerance <=1e-12; token-chain error <=1e-5 on prefix-free fixtures; corrected STOP/alias identity for arbitrary positive-mass tokens |
| Byte stream | independently enumerated small vocabularies, boundary collisions, alternative segmentations, ASCII/code/partial UTF-8/CJK; exact within FP64 tolerance; future suffix change leaves corresponding prior rows bit-identical |
| Export scale | actual full-vocab exporter matches reference on tractable examples; certify approximation if any, or fail exactness claim; measure state growth and cost before large export |
| Cache | byte-exact disk serialization, independent manifest/record hashes, corruption/offset/context/temperature negatives, no empty records, math and overlap gate negatives; audit dense-to-sparse loss and distribution error by domain |
| Loss | sparse-vs-dense reconstructed q value and gradients, FP32 and BF16 finite; stress representative logits and zero tail/top masses; actual CUDA BF16 and autocast; no dropped residual mass |
| Flag off | exact native CE value, gradient, optimizer update, model/checkpoint bytes and deterministic inference; no cache or teacher accesses; same kernel/precision as accepted baseline |
| Prefix causality | native fixed-horizon suffix replacement prefix logits max abs diff == 0.0; existing native prefix suite including boundaries and UTF-8. Check teacher cache prefix rows independently with changed suffixes |
| Inference | added parameters == 0; added KV allocated bytes == 0; exact same inference path and byte vocabulary; flag-off output parity; changed weights after active distillation are expected |
| Donor isolation | training and inference donor_forward_calls == 0, native instrumentation plus dependency/process/network audit; no teacher weights loaded; offline exporter calls accounted separately |
| Throughput | target 1.00x unchanged inference speed; identical model code, shapes, decoding schedule, environment; repeated synchronized CUDA measurements with fixed byte workload and paired order. Report median ratio and variation; exact measured equality is not a statistical requirement. Proposed engineering tolerance: ratio >=0.99 and no structural overhead. Any measured regression beyond tolerance fails; do not silently redefine user's 1.00x requirement without owner approval |
| Hardware | actual single 12 GB RTX 5070 Ti run, no OOM or offloaded teacher; record driver, CUDA, model precision, peak GPU memory, timings and cache I/O |

Any engineering fail blocks promotion. An unsupported or unavailable check is UNVERIFIED, not PASS.

## 5. Primary scientific gate (proposed thresholds, freeze before first use)

Use hard-target BPB = sum of negative log probabilities of actual held-out bytes / (number of loss-bearing bytes * ln 2), aggregated over the same sealed examples and masks for all arms. Lower is better. No teacher target probabilities in the primary metric. Score paired per-seed BPB for A/B/C, overall and stratified (text/code/math, UTF-8 and unfamiliar sources). Report all raw results, including negatives. Predeclare target aggregate and domain weights. Define D_A = BPB_A - BPB_C and D_B = BPB_B - BPB_C per seed.

Required jointly:

1. All five seeds have D_A > 0 and D_B > 0 (one-sided exact paired sign test p=1/32=0.03125 for each comparison; intersection-union gate, no choosing the easier comparator). Report mean, median, minimum and paired uncertainty; with n=5 uncertainty is substantial. Independent rerun is mandatory for SCIENTIFIC_PASS.
2. Mean D_A >= 0.01 BPB and mean D_B >= 0.01 BPB (proposed practical minimum, not historical Nexus baseline). No predeclared protected domain may degrade >0.01 BPB versus either comparator; report domain sample sizes and confidence intervals. Treat underpowered protected evaluations as UNVERIFIED, not proof of no harm.
3. For every C seed, canonical fw128 drift <= +0.01 versus the pinned accepted checkpoint, and <= +0.01 versus paired A if the canonical metric is lower-is-better and comparable. For a higher-is-better native metric, convert to degradation using the canonical definition. Require the existing native guard unchanged; no interpretation switch after outcomes. Report raw values, drift and evaluator hash.
4. Math share <=15%, zero exact 32-byte overlap, no observed data contamination or future leakage, all engineering gates pass, no teacher calls during student training/inference. No consumed-trial replay or substitution.
5. Independent cold reproduction on the same frozen design with independently verified custody, fresh disjoint evaluation data and a separately authorized fixed budget. No hyperparameter edits after sealed results. Promotion only after independent qualification and owner authorization.

If gains are absent versus B, the teacher-specific hypothesis is falsified at the tested budget; if versus A alone, no practical advantage; if any guard fails, reject candidate regardless of BPB. If exporter exactness or custody is unverified, scientific result is uninterpretable, not positive or negative evidence about distillation itself.

## 6. Negatives and diagnostics

Before new trials, freeze and separately budget diagnostic arms: shuffled teacher rows (within domain/entropy bins), uniform-tail-only or matched smoothing, dense teacher byte distributions on tractable subset versus K=8 and K=16, and teacher-forced segmentation as an intentionally invalid leakage sentinel (never a candidate). Report teacher entropy, top-K mass, dense-versus-reconstructed total variation and KL (including zero-support failures), domain distribution, alternative segmentation mass and export cost. Detect if C simply regularizes or if conditional teacher information matters. If approximation dominates, improve exporter in a new DEV protocol; do not tune on consumed sealed trials. If exact exporter is infeasible at full scale, stop or preregister a bounded approximation with explicit error bounds and new claims.

## 7. Evidence and outcome recording

For each run: repo/PR/SHA/tree, runner and device, baseline/cache/exporter/evaluator hashes, seed, frozen arm/config, exact steps/bytes, math share, overlap audit, teacher-call count, BPB by domain and aggregate, fw128 raw/drift, peak VRAM, throughput, time, export cost, full native test results, disposition and artifact hashes. Preserve failed/aborted runs and first-use ledger; no retry on uncertain custody. Publish only through authorized project paths. Distinguish ENGINEERING_PASS, SCIENTIFIC_PASS/FAIL/UNVERIFIED, DEPLOYMENT_AUTHORIZED/NOT_DEPLOYED. Never claim new intelligence or retention from fixture results.

## 8. Executed standalone development fixture (not the scientific gate)

CPU PyTorch 2.10.0+cpu / pytest 9.0.2. A tiny single-layer causal transformer, 16 labeled examples, four fixed contexts, known synthetic oracle, matched initialization, 70 optimizer steps, T=1, alpha=0.7, and entropy-matched scalar label smoothing for each seed. Teacher probabilities are cached to disk. Metric is exact expected BPB under an independent draw from the synthetic oracle conditional on those same four contexts; no finite held-out corpus, unfamiliar transfer, real donor or full Nexus checkpoint. Synthetic test overlap guard uses a dummy held-out stream; it is not a real contamination audit. Deliberately information-rich teacher fixture is a mechanism smoke test, not an independent empirical claim.

| Seed | A hard CE | B smoothing | C offline KL |
|---:|---:|---:|---:|
| 11 | 11.846294 | 6.583156 | 4.025309 |
| 23 | 12.424805 | 6.627120 | 4.020548 |
| 37 | 11.830900 | 6.522201 | 4.036249 |
| 51 | 12.281609 | 6.681705 | 4.034156 |
| 79 | 11.955514 | 6.485123 | 4.022178 |
| Mean | 12.067823 | 6.579862 | 4.027688 |

Final standalone suite: **19 passed**. Initial run: 17 passed / 2 failed (BF16 gradient reference cast separately for CE and KL, rounding each contribution before accumulation). Corrected reference accumulates on one FP32 tensor then casts once, matching the declared active-loss precision; no tolerance relaxation. Final BF16 check uses <=1e-7 absolute gradient tolerance on the fixture. This is CPU validation, not CUDA validation. No actual Nexus inference, fw128 or production scientific outcome measured. No repo write or deployment performed.

## 9. Integration sketch

```python
# At startup, only when alpha > 0; digest from frozen external manifest.
reader = OfflineByteDistillReader(cache_dir, expected_manifest_sha256=pin)
criterion = ByteKLDistillationLoss(alpha=alpha, temperature=1.0)
# For a contiguous document context, logits for inputs doc[:-1] predict doc[1:].
# Use the original document bytes and exact positions; stack per-document slices
# into the matching [B,T,K] CachedByteBatch, and move targets/logits as usual.
rows = reader.read_document(doc_index, doc, start=1, length=len(doc)-1)
loss = criterion(logits, targets, rows)  # example logits [T,256], targets [T]
# alpha == 0: do not instantiate reader or fetch cache, use original native CE.
```

The reference writer takes one dense document tensor at a time, uses an in-memory exact held-out window set, and performs Python record packing. Reader verifies SHA at startup and expects immutable cache files, uses per-read file access and rehashes the supplied document to verify alignment. Not hardened against hostile concurrent file mutation or concurrent writers. Profile and qualify mmap/sharding/immutable custody before large runs. GPU-side validation may synchronize; move verified checks out of hot path only under a separately qualified interface. Dense student logits remain necessary; the loss avoids a dense teacher tensor, not student softmax. No external dependencies beyond PyTorch and stdlib for implementation, pytest for tests.
