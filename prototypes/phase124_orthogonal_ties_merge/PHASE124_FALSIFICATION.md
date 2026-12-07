# Phase 124 — Orthogonal TIES specialist fusion

Status before CPU run: SCIENTIFIC UNVERIFIED; standalone only. No native first-use.

## Frozen CPU protocol

Seeds 11/22/33/44/55; authored disjoint UTF-8 strings; no math/formal training bytes; no donor. 48-wide bigram MLP, common base trained 80 AdamW steps on separate prose, then frozen feature extractor. Each specialist trains only the same readout for 60 full-document updates; joint trains the same readout for 180 interleaved updates, matching total per-domain examples and optimizer steps across the specialist pipeline. LR .02. No holdout tuning. Equal-weight naive average, TIES with 25% per-tensor retention and alpha=1, TIES plus null-space projection on readout input second moment from separate calibration text, relative eigenvalue cutoff 1e-8. No projection of other tensors (unchanged). Exact vote ties abstain, stable trim ties by flat index. Report base, individual specialists, all merge arms, joint, per-domain BPB and anchor proxy. Frozen proxy gate: every seed protected BPB <= both naive and joint on each domain; mean gain >= .01 BPB vs each control; each seed anchor proxy drift <= +.01 versus base. No post-result retuning. A negative proxy result is valid engineering execution, not an engineering failure. The small joint arm is budget-matched, not proven converged. Math share 0% by actual UTF-8 bytes: all training docs are non-math; no formal verification tasks. No external packs available, so external overlap remains unverified.

## Native falsification (not run)

Before native compute: immutable owner-approved preregistration, exact SHA/tree, common base and specialist provenance (matching architecture, byte mapping, parameter alignment and checkpoint lineage), corpus SHA-256s, 5 seeds and protected holdouts including fw128/fw192 and official packs. Enforce zero shared 32-byte windows; math/formal training byte share <=15% by actual bytes. Same total unique/seen domain data, matched compute and examples, include converged independently validation-tuned joint and naive controls plus unprojected TIES and projection-only ablations. Evaluate all five repository pillars. Require zero per-domain regression against strongest control, mean >= .01 BPB gain, every seed fw128 <= base +.01, no native safety regressions. Reject candidate on any failure; do not tune on holdouts. Measure native 100-probe exact prefix causality, native INT8 verify/repack/generate/Fast-KV parity, zero added parameters/KV bytes and same inference graph; benchmark latency separately (1.00x is structural target, not measured here). Full native regression, independent replication, owner acceptance separately. Projection protects only calibrated linear inputs, not held-out loss or upstream nonlinear changes; full-rank covariance can erase the entire update. FP64 tensor sort/stack and eigensolve incur offline memory/time, unprofiled at 122.1M. Reference codec is not native INT8. No native deployment or release.

Run from this directory: `python -m pytest -q -s` (PyTorch + pytest).

## Executed standalone CPU smoke

Python/PyTorch 2.10.0+cpu, pytest 9.0.2, single-thread deterministic CPU. `5 passed in 3.14s`. 26,928 parameters per arm; no KV state or extra inference modules. Exact alpha-zero state bits, exact 100-probe prefix causality, reference INT8 payload/scale save/load and fixed-scale repack passed. No donor execution path. No native speed, GPU memory, fw128 or native codec measurement.

Corpus SHA-256 (JSON encoding in test): `b371db95310a077c641390c22fae43a485fd69013f6211018df25be0a080aa47`.

All values below are BPB (lower is better), rounded to 6 decimals. The full precision gate uses unrounded values.

| Seed | Arm | Prose | Code | Instruction | Anchor proxy |
|---:|---|---:|---:|---:|---:|
| 11 | base | 7.584935 | 13.008970 | 8.547201 | 8.830851 |
| 11 | joint | 5.315161 | 4.487554 | 5.215796 | 5.132860 |
| 11 | naive | 6.396219 | 6.536287 | 6.234111 | 6.046879 |
| 11 | ties | 7.992837 | 9.191370 | 8.839782 | 7.903044 |
| 11 | protected | 7.226004 | 12.304068 | 8.204436 | 8.497628 |
| 11 | specialists | 6.165966 | 6.313085 | 6.929596 | — |
| 22 | base | 7.456871 | 11.871488 | 8.252789 | 8.280665 |
| 22 | joint | 4.942695 | 4.237992 | 4.926598 | 4.814074 |
| 22 | naive | 6.138493 | 7.286906 | 6.010876 | 5.558473 |
| 22 | ties | 8.531937 | 10.258132 | 9.514463 | 9.036425 |
| 22 | protected | 7.521711 | 11.433303 | 8.129519 | 8.332789 |
| 22 | specialists | 6.222978 | 5.689462 | 7.425947 | — |
| 33 | base | 7.395535 | 12.300919 | 8.393145 | 8.185225 |
| 33 | joint | 5.051421 | 4.121347 | 5.136628 | 5.144682 |
| 33 | naive | 6.100432 | 6.254108 | 6.232483 | 6.063255 |
| 33 | ties | 7.640483 | 8.503749 | 8.125276 | 8.157201 |
| 33 | protected | 7.158671 | 11.703495 | 8.128482 | 8.042191 |
| 33 | specialists | 5.944085 | 5.879781 | 7.028737 | — |
| 44 | base | 7.485361 | 13.408920 | 8.810798 | 9.299362 |
| 44 | joint | 5.197113 | 4.360896 | 5.125354 | 5.220579 |
| 44 | naive | 6.501915 | 6.834359 | 6.297024 | 6.377882 |
| 44 | ties | 8.872546 | 10.119100 | 9.305328 | 9.865874 |
| 44 | protected | 7.281903 | 12.575065 | 8.471348 | 9.091268 |
| 44 | specialists | 5.856039 | 5.454437 | 7.629092 | — |
| 55 | base | 7.300518 | 13.037156 | 8.536762 | 8.248446 |
| 55 | joint | 5.050788 | 4.259229 | 5.244415 | 5.217887 |
| 55 | naive | 5.804606 | 6.726774 | 6.075992 | 6.100615 |
| 55 | ties | 7.972453 | 10.193884 | 8.903603 | 9.110538 |
| 55 | protected | 7.161987 | 12.583218 | 8.266991 | 8.034540 |
| 55 | specialists | 5.841325 | 6.566071 | 6.939338 | — |

Proxy gate: **FAIL**. Protected TIES lost to both joint and naive on all 15 domain/seed comparisons each. Anchor drift versus base by seed: -0.333223, +0.052124, -0.143035, -0.208094, -0.213906. One of five exceeded +.01. Projection did not guarantee held-out anchor preservation. No retuning. ENGINEERING: standalone PASS; SCIENTIFIC: negative proxy / native UNVERIFIED; DEPLOYMENT: not authorized or executed. No reason to promote or spend native GPU budget on this configuration without a new frozen hypothesis.
