# Phase 133 — preregistration and falsification

Status: standalone DEV diagnostic only; no Nexus checkpoint, qualification runner,
production integration or scientific first-use authorized. Thresholds below fixed
before local diagnostic execution, not a committed native preregistration.

## Hypothesis and limits

CAD uses the same model twice: conditioned on context + query + generated prefix,
and on query + the identical generated prefix. It amplifies changes caused by
context, not truth itself. Incorrect retrieved text can be amplified. No weight
updates or new parameters. No donor. Additional growing KV is unavoidable when
both streams are active. For ordinary attention with L layers, H_kv heads, head
dimension D and element bytes s, extra prior KV = 2 L H_kv D s (|query| + t),
excluding metadata/allocator overhead and any architecture-specific state.
Lazy gating may avoid prior entirely or defer work; replay can cost more than it
saves. Pending raw bytes also grow until the next activation. This is not a
zero-cache technique. Entropy is in nats; Phase 94 calibration is an injectable
adapter, not integrated. A zero alpha or empty context skips prior allocation.

## Frozen local diagnostic

Seeds 13301–13305, 64 synthetic keys/seed, 512 training samples/key. Learn
conditional categorical logits from noisy synthetic observations with stale
answer prevalence 0.72 and context reliability 0.72. Random distinct printable
answer byte pairs per key. Laplace count smoothing; unseen bytes retained. Test
updated context (opposite stale answer) and consistent context on the same keys,
with no held-out training records reused as test prompts. The keys and answers
are intentionally familiar; this is counterfactual retrieval, not unseen-key
transfer. Conditional count lookup is deliberately simple and not a 122M model.
No post-result alpha tuning. Compare identical model, prompts, greedy policy,
1-byte exact answers; Standard RAG alpha=0 vs CAD alpha=.5, mask=.1. Measure
negative control: stale/incorrect retrieval where the real target is the newer
answer; report separately (not expected to improve). Timing: CPU, warm both arms,
three alternating paired sweeps, median per-arm total elapsed, ratio CAD/RAG;
includes prefill, score and greedy decode, not retrieval or GPU synchronization.
Also run multi-step causality/cache unit tests. Diagnostic thresholds: mean
counterfactual improvement >= 10 percentage points, positive in >= 4/5 seeds,
non-conflict degradation <= 2 points in each seed, median of seed latency ratios
<= 5.0 (CPU fixture only). Do not reinterpret failed thresholds; record them.

## Native qualification required before promotion

Commit preregistration before scored native compute, pin candidate + checkpoint
and corpus hashes, exact INT8 restore/repack, run full regression and 100 exact
prefix probes; verify actual adapter cache ownership, positions, window eviction,
context truncation, BF16/INT8, and alpha=0 byte parity on real baseline. Evaluate
five held-out seeds with paired, updated, stale, consistent, irrelevant, conflicting
and adversarial documents; hold retrieval and byte budgets fixed; verify no train/
eval overlap outside intended familiar facts and enforce repository leakage rules.
Score free-running full UTF-8 answer exact match, abstention, code/traceback repair,
prose/instruction and all five pillars independently; preserve safety firewall.
Proposed native gate (owner freeze required): >=10 pp mean conflict gain, >=4/5
positive seeds, no seed >2 pp non-conflict loss, <=2.2x median end-to-end decode
latency, p95 reported, peak VRAM fits 12 GiB, fw128 <=+0.01 BPB on unchanged
standard path AND separately report active CAD anchor performance. Compare
Standard RAG, CAD, masked CAD and entropy-gated CAD; report tokens as bytes,
cache bytes, forward calls, processed bytes and retrieval trust failures. No
promotion on synthetic accuracy; report harmful context amplification. Exact
weight custody does not establish unchanged active-CAD predictions or fw128 BPB.

## Local diagnostic receipt (CPU, PyTorch 2.10.0+cpu, pytest 9.0.2)

Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -s --disable-warnings`

10 passed in 1.73 s. One execution; timings are noisy and hardware-specific.

| Seed | RAG conflict | CAD conflict | RAG consistent | CAD consistent | Latency ratio |
|---|---:|---:|---:|---:|---:|
| 13301 | 34.375% | 100% | 100% | 100% | 4.5717x |
| 13302 | 42.1875% | 100% | 100% | 100% | 4.1341x |
| 13303 | 50% | 100% | 100% | 100% | 4.7662x |
| 13304 | 43.75% | 100% | 100% | 100% | 4.5411x |
| 13305 | 51.5625% | 100% | 100% | 100% | 5.3265x |

Mean conflict accuracy 44.375% -> 100%, +55.625 pp; 5/5 positive;
consistent loss 0 pp in all seeds. Wrong-context exact accuracy 0% in both
arms in all seeds. Median latency 4.5717x, passing local threshold but above
proposed native target; no speed claim. ENGINEERING: standalone PASS;
SCIENTIFIC: native UNVERIFIED; DEPLOYMENT: NOT AUTHORIZED.
