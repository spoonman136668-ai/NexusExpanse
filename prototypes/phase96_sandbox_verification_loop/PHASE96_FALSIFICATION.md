# NexusExpanse — Phase 96 falsification protocol

**Uncertainty-Triggered Sandbox Verification Loop (Think → Execute → Revise)**  
**Status:** Proposed pre-registration; standalone engineering prototype only. No native model experiment, integration, deployment, or scientific gain is claimed. Freeze the decisions below and record their hashes before first evaluation. Do not change thresholds after seeing test outcomes.

## 1. Hypothesis and non-claims

H1: Phase 94's causal epistemic error score selects drafts where local executable evidence improves final correctness. Conditional verification (C) beats single-shot generation (A) and preserves most of always-on verification's (B) correctness while reducing execution cost.

H0: C yields no practically meaningful improvement over A, loses too much accuracy versus B, or does not reduce B's tool/latency cost. A scripted correction fixture, successful execution, extra decoding, and sandbox security tests are not evidence of learned uncertainty calibration or self-correction. Printing a value does not establish that it is right.

User-supplied baseline (not independently checked here): 100% raw UTF-8 bytes 0–255; 122.1M active parameters; 4L lower stem + 12L boundary-selective upper core; 200+ B/s decode. Preserve `fw128` exactly as implemented in the accepted baseline; do not reinterpret it as a particular window size, throughput setting, or benchmark without checking the native contract.

## 2. Hard gates before a scientific run

Record repository, exact baseline/candidate commit and tree hashes, clean working tree, checkpoint and tokenizer-free byte-interface hashes, Phase 94 implementation and calibration hashes, full runtime configuration (including `fw128`), dependency and harness hashes, runner identity and ownership, OS/kernel/Python/PyTorch/CUDA versions, hardware and clocks. Use the accepted native model unchanged; no donor, gradient, weight edit, extra model layer, adapter, learned head, or new cache object. Keep unrelated branches, releases and project infrastructure untouched. Require explicit owner execution authority and single-use run custody; never replay uncertain or consumed trials.

| Invariant | Required native proof | Standalone evidence |
|---|---|---|
| Raw bytes only | Input IDs and emitted bytes are 0–255, UTF-8 framing exact; no tokenizer or text normalization. | Exact byte-level context and Unicode round-trip tests. |
| Added parameters = 0 | Compare named parameters, parameter counts and active parameter accounting across arms. | Controller is a plain Python object; toy PyTorch parameter count unchanged. |
| Base-weight delta = 0.0 | Check checkpoint hashes and bitwise equality of all loaded weights before/after each arm; no optimizer. | Toy tensor equality, data pointers and max absolute delta 0.0. |
| Added KV bytes = 0 | Same native cache configuration, allocation and measured peak allocated KV storage; report occupied positions separately. | Controller allocates no KV; toy preallocated buffer unchanged. |
| `donor_forward_calls == 0` | Instrument every forward route, assert count zero across arms; no external inference. | No donor interface; fixture counter stays zero. |
| Prefix causality = 0.0 | Reuse native prefix-causality harness and test equal prefixes with diverging future drafts/results; exact max logit/state delta 0.0, no look-ahead. | Exact controller prefix equality; not a native logit test. |
| `fw128` unchanged | Verify native config and behavior/hash; rerun existing fw128 regression. | Not connected to native model. |
| Security and regression | Full regression on candidate SHA and target platforms; independently qualify isolation on the actual runner. | Standalone pytest results only. |

**KV interpretation:** Adding result bytes to a variable-length cached prefix generally increases occupied KV positions and may increase allocated KV bytes. No architecture-added KV and no extra allocated storage are not the same claim as no extra occupied positions or traffic. If the literal zero incremental KV allocation cannot be met with the existing fixed-capacity native cache, test a separately authorized cache-free replay path under identical conditions for A/B/C, or fail the invariant. Do not silently alter `fw128`, evict context, compress bytes, or claim equal storage based solely on a toy fixture. Report peak allocated KV, occupied positions, total KV traffic and peak GPU memory separately. A replay path, if used, is an explicitly different configuration, not an unchanged-native result.

## 3. Controller and adapter contract

- Keep `generate(prefix: bytes) -> bytes` append-only. The adapter emits only new bytes (not a repeated prefix); complete UTF-8 at draft boundaries is required. No Unicode normalization, tokenization, hidden teacher call, or retroactive state edits. The model owns its existing inference interface. `score(prefix_with_draft: bytes) -> float` returns Phase 94's existing causal `p_err` in [0, 1], without gold labels or future output. Compute at draft boundaries only. Nonfinite scores fail closed.
- Trigger C if `p_err >= tau` OR the newly generated continuation contains a check delimiter. Exact balanced `<check>...</check>` takes precedence; one block per draft. Malformed or empty blocks consume a protocol-error round, never execute. Score-only triggers accept an exact Python fenced block or treat the entire new continuation as a raw Python candidate. No heuristic extraction from old context. A declared `<final>...</final>` is an explicit final answer; C still triggers if its score is high. B checks every draft unless a declared final follows a successful check. A never calls the sandbox. All arms use the same initial prompt and framing contract; do not compare prompts that provide different task information.
- Each attempt (including extraction errors) consumes one round, maximum 3; each successful isolation attempt or recoverable execution error permits one revision. At most four generation calls. No execution on unsupported/failed isolation; terminate rather than use a weaker fallback. A final revision after round 3 is not checked, even if it requests another check; log `round_limit` where applicable. Never describe final answer as verified solely on this basis.
- Append exact `<result>` + output bytes + `</result>`; stdout and stderr share a 2,048-byte cap. Preserve valid UTF-8 prefix when capped; never normalize ordinary output. For silent failures, produce an explicit synthetic diagnostic (not claimed to be subprocess output). Non-OK events also prepend a separate controller-authored `<status>...</status>` frame so partial stdout cannot be mistaken for success. Store status, exact bytes and frame offsets out-of-band in the trace. Delimiter-looking stdout is untrusted data and never re-parsed as controller commands. The model can still be influenced by untrusted text; no claim of prompt-injection immunity.
- Parent deadline ≤2.0 seconds per execution, address-space cap ≤128 MiB, CPU soft/hard limits ≤1/2 s, source ≤4,096 bytes, AST ≤1,024 nodes. Max three attempts imply ≤6 s nominal sandbox deadline budget (spawn/reaping/scheduling can add latency; measure actual end-to-end time). Every check uses a fresh isolated Linux x86-64 subprocess with a default-kill seccomp syscall allowlist, no inherited nonstandard FDs, no shell, no inherited secrets in environment, and resource limits. Only restricted Python and allowlisted math are supported; no unrestricted Python packages or I/O. Native Windows/macOS/other ABIs fail closed. Linux qualification is not Windows qualification; WSL or a separate OS-isolated worker requires owner-approved adapter/qualification. No silent AST-only Windows fallback.
- Context cap is explicit and worst-case result/status space is reserved before execution. Use the existing native context capacity, not the toy default 16,384 bytes unless equal. Bound the native generator's total new-byte budget and deadline separately (the reference callback cannot interrupt a hung model). Do not silently truncate prior context. A context-cap stop is recorded as such and scored by the frozen grading policy.

## 4. Arms and controls

| Arm | Treatment | Sandbox attempts | Draft/revision policy |
|---|---|---:|---|
| A — Single-Shot Decode | Existing native model; no tools | 0 | One generation, same total generated-byte budget; no forced second attempt. |
| B — Always-On Sandbox Loop | Same model and sandbox; no score gating | 0–3 actual subprocess calls; at least one attempted check unless budget/isolation stops | Always attempt each draft; explicit final following an OK execution stops. Invalid extraction consumes a round. |
| C — Uncertainty-Triggered Sandbox Loop | Same model and sandbox; Phase 94 p_err OR explicit check delimiter | 0–3 | Identical round limits, result framing, execution policy, and budget. Stop when not triggered, cap reached, or fail closed. |

Freeze model checkpoint, input prompts, evaluation records, sampling configuration, per-task random seed derivation, max context, total generated-byte budget and max output length, `fw128`, precision, sandbox policy and machine. Use one model loaded at a time with same warm-up policy. No extra hidden scratchpad, verifier, tool oracle, donor, internet, or dataset access in one arm. Tools do not see hidden tests. If the baseline uses deterministic decode, five seed repetitions do not produce independent model draws; record that limitation and treat task IDs as independent sampling units, not repeated deterministic rows.

A/B/C are the primary arms. To rule out extra compute alone, include preregistered secondary controls, separately reported: A-R (same revision calls and byte budget as paired C, but no executable evidence; use a fixed no-result marker), and C-R (random trigger policy with rate frozen from calibration, explicit delimiter rule held equal). No tuning on test cases. If resources do not permit these controls, do not claim uncertainty-specific or evidence-specific causation even if the primary comparison wins.

## 5. Data, splits and seed plan

Use a locally available, versioned, independently graded held-out task manifest of 200 tasks (proposed minimum):

| Domain | Tasks | Share | Independent scoring |
|---|---:|---:|---|
| Verifiable coding | 120 | 60% | Hidden deterministic unit tests in a separately isolated evaluation harness; score final answer, not candidate print output. |
| Math | 30 | 15% | Exact numeric/symbolic answers or independently frozen equivalence rules. No post-hoc tolerances. |
| Logic | 50 | 25% | Frozen truth-table, constraint satisfaction, or independently verified unique-answer checks. |

Math stays ≤15% in every split and in aggregate; no math-only headline metric. Predefine task sources, licenses, IDs, hashes, task-family groups, language/runtime version, hidden tests, expected outcomes and grading normalization. Exclude training/calibration/test overlaps and near-duplicates by source family; no substitution after unblinding. Prefer unfamiliar held-out source families; benchmark provenance and contamination limitations must be reported. No real dataset is bundled with this protocol. Unsupported sandbox syntax is counted as a treatment failure/coverage limitation, not a post-result exclusion. Use a separate, pre-test calibration split (e.g., 100 tasks with the same proportions), disjoint by family, to set tau. Freeze and hash manifests before first use.

Five fixed seeds: `17, 29, 43, 71, 101`. Each of 200 tasks gets all three arms per seed (3,000 primary task-arm-seed rows). Derive deterministic per-task RNG seeds from SHA-256 of a frozen experiment ID, seed and task ID; reuse paired seed across arms. Use a separately seeded, balanced permutation of arm execution order per seed/task to reduce thermal and order bias. Reset model state between tasks; no learned updates, persistent sandbox state or carried conversation. Document deterministic settings and nondeterministic kernels. No paid APIs or external calls.

## 6. Threshold calibration and budgets

Suggested pre-registration choices (owner must approve before any evaluation): tau selected only from calibration grid `{0.05, 0.10, ..., 0.95}`. Use independently scored initial drafts to report calibration reliability, Brier score, and error-detection AUROC; also log trigger coverage including explicit-tag overrides. Select tau on calibration by lowest mean wall time among C settings with pass rate within 1 percentage point of B and at least 20% fewer attempts than B; ties choose higher tau. If no threshold qualifies, record calibration failure and stop or preregister a new distinct experiment without opening the test split. Freeze selected tau, Phase 94 score mapping and exact manifest before test. No tau search on test.

Proposed native budget: same existing `fw128` config; common total newly generated bytes per task (for example 2,048, only if compatible with the accepted baseline), common max prompt/context length, max three check attempts B/C, two-second deadline per check, max four generation calls. A gets the full same generation budget in its single call; B/C share it over initial and revision calls. Result/status bytes are external context, not newly generated bytes; count them separately and include prefill cost. Freeze generation timeout, per-task wall cap and memory budget on runner before opening the test set. If native configuration cannot fit the common budget, fail the preflight rather than silently changing it. Report actual model forwards/FLOPs proxy, bytes generated/prefilled, KV occupancy/traffic, wall time, and GPU memory; equal byte caps do not imply equal actual compute.

## 7. Primary endpoints, statistics and success criteria

For every task/seed/arm, log first-draft correctness, final correctness (strict binary), p_err when measured, trigger reason, each attempt status, candidate/output hashes, exact byte counts, round count, generated/prefill bytes, native forward calls, donor calls, cache allocation/occupancy/traffic, model and sandbox time, end-to-end wall time, failures, and stop reason. Keep task IDs/seed/config/SHA and trace custody in approved evidence storage. No hidden tests or secrets in shared feedback. Grade the final answer with a blind deterministic grader; a missing answer, timeout, unparseable final answer, context-cap failure with no valid answer, or unsupported operation is not silently excluded. If a check fails but the final answer is independently correct, count it as correct and record the failure separately. Infrastructure failures must be classified, not silently relabeled as scientific errors; preserve consumed rows and halt on invariant/custody breaches.

Report overall and per-domain pass rate, paired deltas (percentage points), first-draft→final transitions (wrong→right and right→wrong), attempted/executed checks, trigger coverage, false-negative initial-error rate, p50/p95 end-to-end latency, mean latency, successful answers per minute, model-only bytes/s, sandbox wall time, and cost per correct answer. Plot accuracy versus wall time for all arms, plus per-task paired deltas. A decode rate of 200+ B/s (user-supplied baseline) is not end-to-end throughput once tools and prefill are included.

Primary statistical unit: held-out task (cluster by source family if families span multiple tasks). Aggregate paired outcomes across five seeds within task; use a paired cluster bootstrap with 10,000 resamples and frozen bootstrap seed `9601`. Preserve all arms and seeds for each resampled cluster. Report confidence bounds and all five seed-level results. Use one-sided 98.33% confidence bounds for three directional co-primary criteria (Bonferroni familywise alpha 0.05); two-sided 95% intervals for descriptive endpoints. Evaluate all co-primary criteria, not just favorable ones. If sample is too small for confidence intervals to resolve thresholds, mark inconclusive; no post-hoc sample extension on the opened test set.

**Proposed SCIENTIFIC_PASS criteria (all required, after invariant gates):**

1. C − A final pass rate ≥ +3 percentage points, with lower confidence bound > 0.
2. C − B final pass rate lower confidence bound > −1 percentage point (noninferiority), and point estimate ≥ −1 percentage point.
3. C mean attempted checks at least 20% below B, with upper confidence bound for C/B attempt ratio < 1.0 (if B has zero attempts, criterion fails); also C mean end-to-end wall time at least 10% below B, and C p95 latency ≤2× A p95. Report latency confidence intervals even though wall-time thresholds are operational point-estimate gates.
4. No domain point-estimate regression worse than −5 percentage points versus A; no hidden security or causality violation; no model weight/parameter/cache invariant violation. Report domain uncertainty; small domain samples do not establish domain-level noninferiority.
5. Independent qualification and reproduction under the exact frozen protocol on a fresh disjoint holdout, with new preregistered seeds and the same thresholds. A-R and C-R must also be beaten for claims specifically about evidence and uncertainty selection (paired positive lower bound versus each control for final accuracy or preregistered cost-adjusted accuracy; choose the endpoint before first use). Without those controls, report only observed treatment comparison, not mechanism proof.

Failure to meet any criterion means the phase has not established the stated gain. Distinguish `SCIENTIFIC_FAIL` (valid trial, threshold not met), `INCONCLUSIVE` (insufficient precision), `INFRASTRUCTURE_BLOCKED` (runner/sandbox failure), and `INVARIANT_FAIL` (invalid run). No automatic promotion. Record negative results and diagnose whether the cause is Phase 94 score calibration, extraction/coverage, sandbox latency, extra decoding, self-revision harm, or native integration cost. Do not retune tau on the same test split.

## 8. Standalone use and qualification boundary

```sh
python sandbox_verification_loop.py
python -m pytest -q
```

Runtime imports only Python stdlib. Tests additionally require PyTorch and pytest. The toy PyTorch test intentionally uses a fixed preallocated dummy KV-shaped buffer and known weights; it is not a performance or native cache measurement. The deterministic mock explicitly reacts to exception strings and returns 42 after three attempts; it demonstrates causal routing, not an acquired ability.

Security references for this implementation: Linux kernel seccomp filter documentation (https://docs.kernel.org/userspace-api/seccomp_filter.html); seccomp syscall/ABI details (https://man7.org/linux/man-pages/man2/seccomp.2.html); Python resource limits (https://docs.python.org/3/library/resource.html); Python subprocess deadlines and process-creation caveats (https://docs.python.org/3/library/subprocess.html). Seccomp reduces kernel attack surface; it is not by itself a complete production isolation architecture. Require external review, hostile-input testing, least-privileged dedicated worker identity and approved OS-level containment before executing arbitrary model-generated snippets in production. Startup/reaping may overrun a deadline under host scheduling; observed timeout compliance is measured, not an unconditional real-time guarantee. The allowlist is intentionally narrower than typical benchmark Python, so unsupported syntax must be measured rather than hidden.

**Expected handoff:** standalone files + exact pytest output and hashes; later, native adapter review, accepted SHA/tree custody, actual-runner security qualification, mandatory full native regression and separately authorized scientific first use. No repository change or model training is needed to review this prototype.
