# Phase 123 — Falsification protocol

**Scientific status: UNVERIFIED / standalone only.** No production model, teacher, native checkpoint or repo runner used.

## Frozen CPU protocol (before observing results)
- Five paired seeds: 11, 23, 37, 53, 71. Two-layer causal byte model, width 32, 400 AdamW updates at 0.003, identical initialization and fact identities per slot. Each 20-step block has exactly three REV slots in treatment and zero in control. Same byte targets count and prose/code samples per slot. No math tasks. All 256 output classes are bytes; direction is an out-of-band channel.
- 24 arbitrary one-to-one associations per seed. Sixteen can receive explicit reverse exposure; eight are forward-only in both arms. Greedy exact recall includes newline. Exposed reverse recall measures rehearsal, not reversal-curse generalization. The eight held reverse queries are never trained in either arm. Report FWD-channel held recall too (ordinary inference without REV metadata). Control uses FWD because its REV channel is untrained.
- Primary gate: paired mean held reverse recall gain >= 20 percentage points, positive in at least four seeds, and forward recall >= 80% in both arms (otherwise capacity not established). Mean forward retention loss <= 5 pp and per-seed loss <= 10 pp. Mean prose and code held-out BPB drift each <= 0.10. Anchor proxy delta <= +0.01 BPB per seed, not native fw128. Native fw128 <= +0.01 and production matched evaluation required before promotion. Math share <= 15%, here zero. No threshold changes after results.
- Negative controls: FWD-only matched compute and identities; held reverse vs explicit exposure; held reverse using FWD channel. Future qualification must include a no-direction reverse-augmentation control, same compute and target exposure, larger corpora and native pretrained weights.

## Architectural notes
Fixed-zero FWD row is never read; a Python branch skips addition entirely. Shared weights change during training, so initial equality does not imply retention. REV retains relation label with inverse traversal semantics; arbitrary natural relations need explicit inverse templates or metadata. Unicode reversal operates on delimited segments, not raw byte reversal. Fixed context padding ensures identical CPU kernel shape for strict prefix comparisons; not a production streaming implementation. KV test checks structural MHA bytes, not measured allocation. A 768-wide table costs 1,536 parameters, or 0.00126% of 122.1M; toy overhead is larger. INT8 tests preserve quantized payload, scales and decoded logits across reload, not original FP32 logits. No speed ratio claimed without native measurement. Dependencies: torch and pytest.

## Run
`python -m pytest -q -s test_bidirectional_reversal.py`

## Observed standalone receipt
PyTorch 2.10.0+cpu, pytest 9.0.2, single CPU thread, deterministic algorithms. 12 passed in 23.26s. Ten model fits / 4,000 updates, 60 REV batches per treatment seed. No native runner or production checkpoint. Branch observed at `2bf3274a53ce132c22c960d0e28e9a88fcaf639f`, tree `82ea06f716083a087124e0a7aa56d3bdc939de66` (not the execution source).

| Seed | Control / REV forward | Control / REV exposed reverse | Control / REV held reverse | Control / REV prose BPB | Control / REV code BPB | Anchor proxy delta |
|---|---|---|---|---|---|---|
| 11 | 100 / 100% | 0 / 81.25% | 0 / 0% | 6.828219 / 7.376176 | 4.232462 / 4.136412 | +0.079790 |
| 23 | 100 / 100% | 0 / 93.75% | 0 / 0% | 6.656425 / 7.389151 | 4.611411 / 4.648008 | -0.712058 |
| 37 | 100 / 100% | 0 / 93.75% | 0 / 0% | 7.639855 / 7.158547 | 4.524627 / 4.432093 | -0.252662 |
| 53 | 100 / 100% | 0 / 68.75% | 0 / 0% | 7.075182 / 7.094470 | 3.705844 / 3.899907 | +0.139160 |
| 71 | 100 / 100% | 0 / 87.50% | 0 / 0% | 7.221204 / 7.046172 | 3.591127 / 3.533606 | +0.629946 |
| Mean | 100 / 100% | 0 / 85% | 0 / 0% | 7.084177 / 7.212903 | 4.133094 / 4.130005 | -0.023165 |

Held reverse recall in FWD channel also 0% across all seeds. Prose drift +0.128726 exceeds +0.10 gate. Code mean drift -0.003089; two seeds regress. Anchor proxy fails per-seed threshold in three seeds. Native fw128, native 100-probe causality, native INT8 repack, multi-domain generalist regression, actual KV allocation and throughput remain unverified. Toy parameters 35,072 -> 35,136 (64 added). Engineering PASS (standalone); CPU scientific gate FAIL; production SCIENTIFIC UNVERIFIED; DEPLOYMENT NOT AUTHORIZED. No promotion. The preregistration was written locally before the run, not committed remotely; no independent qualification. No claim of generalist gain.
