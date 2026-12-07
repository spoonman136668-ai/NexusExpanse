# Phase 149: finite-hypothesis active diagnostic inference

Standalone CPU reference; no Nexus runtime integration. Repository AGENTS.md inspected at 06944ed6ab330d340318bd0657b32c0ce94ec8cd. This is a locally frozen synthetic engineering smoke protocol, not the repository's committed preregistration for production qualification.

## Frozen protocol (before local execution)

- Five seeds: 11, 23, 37, 41, 53. Each seed has 32 shuffled cases, four for each of eight possible faulty files. Uniform prior; three binary subsystem tests and eight individual file inspections, all 98% reliable, conditionally independent given the cause. Costs 0.02 and 0.01 respectively in units of terminal MAP error. Simulated byte observations b"yes"/b"no"; no tokenizer, training, donor, or real tool execution.
- Same menu, hidden truth, potential observations, prior, five-action budget, confidence threshold 0.90 and no-repeat rule for random, goal-only (beta=0), and active (beta=1 in inverse nats relative to risk). Random is the passive tool-selection control, not a passive neural model. No policy sees the hidden truth or unqueried observations. Tie-break by action name. Stop at confidence >= threshold, budget, or exhaustion. Unknown/impossible observations abort without retry.
- Risk = expected terminal MAP classification error + action cost. Information gain = prior entropy minus predictive-observation-weighted posterior entropy, in nats. One-step greedy objective, not full horizon policy search or a general variational active-inference implementation. Likelihoods are supplied, not learned.
- Solve = correct MAP cause at confidence stop. Wrong confidence stops and budget/exhaustion misses are failures. Report per-seed solved/32, wrong stops, mean steps among successes, and mean actions across all cases. Primary efficiency metric is failure-penalized steps: correct solve uses actual steps; any failure costs the full five-action budget. This avoids survivor bias. Require active solve rate >= both controls and >=25% fewer failure-penalized steps than each control, pooled AND in all five seeds, no more wrong stops than either control, and zero base model drift. Report negative outcomes; do not retune from these seeds. Success-only steps are secondary. No claim of production benefit even if synthetic gates pass.
- Engineering checks: exact Bayes formula within FP64 tolerance 1e-14, non-negative information gain, zero impossible-observation mass rejected, strict budget, immediate confidence stop, deterministic replay, no retry on failure, zero added neural parameters and bit-identical isolated dummy base weights/logits. No KV implementation or donor invocation exists in this prototype.

## Production falsification (not executed)

Before real tools or GPU use, commit a separate preregistration with pinned branch/tree, accepted checkpoint and corpus manifests, runner, tool contracts and action costs. Calibrate likelihoods on disjoint training/calibration incidents; freeze hypotheses, including an unknown-cause/abstain option, and test held-out multi-file bugs with independently verified ground truth. Include correlated, misleading, unavailable, and uninformative tools; matched random, goal-only, and strong non-epistemic diagnostic planner controls with identical action/information/compute budgets. Report calibration, wrong confident stops, abstention, wall time, tool cost and failure-penalized steps. Require the same five-seed gain and solve criteria plus independent reproduction; no post-result tuning. Validate Phase 96/105/55 adapters through an owner-approved allowlist with timeouts, read-only scope, firewall and no retries on unknown custody. Full repository regression, exact prefix causality (100 probes), INT8 replay, flag-off parity, fw128/fw192 and five-pillar evaluations, 15% math byte cap if training, and RTX target qualification remain mandatory. Zero drift in a dummy model is not actual Nexus anchor evidence. No deployment or promotion authorized.

## Local results (2026-12-07)

Python/PyTorch 2.10.0+cpu, pytest 9.0.2, CPU, one Torch thread during tests. `python -m pytest -q -s`: 24 passed in 2.95 s. No GPU, production runner, or model checkpoint used. Frozen source SHA-256: controller `9674b1a55fe714c71019677de4efc73748f55f7e3af93fe2dca4cbe1bd778407`, tests `61d370ec7f8e4b3229e55198eb95dda99f3d3c1148ee9f525b629f2616ad4f7e`, pre-result document `58d617853cf22f13460c4ba837a7190b41f3d42042c1ae28d2bb3c5ae2a7d9ab`.

Each tuple is (correct solves, wrong confident stops, total actions on correct solves, total actions on all cases).

| Seed | Random | Goal-only | Active |
|---|---|---|---|
| 11 | 18,3,67,133 | 15,7,52,125 | 31,1,93,96 |
| 23 | 16,0,55,135 | 20,0,72,132 | 30,2,90,96 |
| 37 | 15,2,55,138 | 18,1,64,132 | 30,2,90,96 |
| 41 | 13,1,45,140 | 20,1,72,132 | 30,2,90,96 |
| 53 | 20,2,63,119 | 20,0,72,132 | 31,1,93,96 |
| Pooled | 82,8,285,665 | 93,9,332,653 | 152,8,456,480 |

Pooled solve rates: 51.25%, 58.125%, 95.0%. Mean successful steps: 3.47561, 3.56989, 3.0. All-case mean steps: 4.15625, 4.08125, 3.0. Failure-penalized steps: 4.21875, 4.16875, 3.1. Pooled reductions: 26.52% vs random, 25.64% vs goal-only. Per-seed reductions vs random/goal: 28.47/28.47%, 25.93/24.24%, 28.57/25.37%, 28.57/24.24%, 20.33/25.76%. Wrong confident stops violate per-seed safety criterion (e.g. seed 23). Success-only reductions are 13.68% and 15.96%, below 25%.

**ENGINEERING PASS (standalone only); SYNTHETIC SCIENTIFIC GATE FAIL; PRODUCTION SCIENTIFIC UNVERIFIED; DEPLOYMENT NOT EXECUTED.** Do not promote. No result-dependent parameter changes. Balanced group tests encode highly informative partitions and the simulation supplies correct likelihoods; real diagnostic value remains unverified. Controller has finite external state (likelihood tables, posterior and trace), not neural weights or KV storage. Tool callbacks are not a security sandbox; native adapters require separate qualification.
