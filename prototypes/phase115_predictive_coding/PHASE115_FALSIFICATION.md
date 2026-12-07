# Phase 115 — Local predictive coding

**SCIENTIFIC UNVERIFIED — standalone only.** No integration, native runner, production checkpoint, or donor. This is an analytic local-error raw-byte MLP, not a demonstrated attention implementation or a claim of biological equivalence.

## Frozen standalone protocol

- Five seeds: 11, 22, 33, 44, 55. Identical initial weights and document order, 16 epochs, six authored training documents and three distinct held-out documents, no crossing document boundaries. 4-byte causal input window, width 48, three linear maps, tanh before noninitial maps. 256 output classes. Target is the next UTF-8 byte, not a token. CPU FP32, one thread. Random uniform reference = 8 BPB; also compare each initialized network.
- PC: 20 simultaneous local latent steps, initial step 0.25, up to 16 halvings for a nonincreasing energy; weight LR 0.5 capped by a local conservative quadratic curvature bound. BP: ordinary SGD at 0.5. Same number of examples and weight steps; compute/time not matched. No hyperparameter search on held-out data. Report all seeds, even failures.
- Smoke gate: every PC seed must beat uniform 8 BPB and its own initial BPB by at least 0.1; no global autograd in PC; exact causal prefix comparison; finite and nonincreasing relaxed energy, actual hidden weight updates, no added inference state. Compare against BP without requiring PC to beat BP for an engineering pass.
- Scientific gate (future, not established by this smoke): frozen external document-level splits, stronger tuned BP control using validation only, unigram and n-gram controls, equal examples AND separately equal compute/time comparisons, at least five seeds, independent reproduction. Require PC held-out BPB within +0.05 of strongest BP and at least 0.05 better than strongest non-neural control, in every seed, with >=20% measured peak activation memory reduction or >=20% wall-time benefit at matched BPB; otherwise falsify the claimed advantage at that budget. Stop on nonfinite energy, leakage, causality or state violation. No promotion based on smoke.
- Record depth 2/4/8/16 explicit PC latent bytes and BP unique saved nonparameter storage. These are different components, not equivalent peaks. PC additionally holds errors, candidate states and local products; both scale with depth. Future gate must measure allocator peak on target hardware after warmup, subtract matched baseline, include all scratch and gradients, synchronize GPU timing. CPU step times include relaxation and acceptance checks; no CUDA claim.

## Derivation and caveats

Let f_i(h)=W_i a(h)+b_i, a identity for the input, tanh otherwise. e_i=h_i-f_i(h_{i-1}). For hidden states the negative energy derivative (per position) is -e_i + a'(h_i) * (e_{i+1} W_{i+1}); at the logits it is -e_L + onehot(y) - softmax(h_L). The local update is W_i += lr * e_i^T a(h_{i-1}) / N, bias += lr * mean(e_i). Input is clamped. Weights are fixed during relaxation. CE nudges output instead of hard-clamping logits. Weight energy decreases at fixed relaxed states; neither relaxation nor that decrease guarantees free-forward BPB improvement. The global scalar line search and exact transpose feedback are limitations for biological plausibility. No recurrent state or attention cache exists in this small model; no claims about 122M inference VRAM or attention integration. Extending to attention needs an explicit block-local analytic VJP and causal evaluation; do not silently use global autograd.

Background: Whittington & Bogacz (2017), https://pubmed.ncbi.nlm.nih.gov/28333583/ ; see also https://pmc.ncbi.nlm.nih.gov/articles/PMC8970408/ .

Run `python -m pytest -q` and `python predictive_coding_trainer.py` from this directory. The benchmark is a controlled smoke, not a natural-language scientific qualification. Exact prefix parity is tested on CPU; other kernels/platforms unqualified.

## Observed CPU standalone evidence (2026-12-07)

ENGINEERING: PASS, 10/10 pytest tests in 9.12 s (PyTorch 2.10.0+cpu, pytest 9.0.2, one thread). No native NexusExpanse suite, RTX runner, baseline checkpoint, fw128, INT8, or release qualification performed. SCIENTIFIC: UNVERIFIED; negative matched-example result. DEPLOYMENT: NOT AUTHORIZED / NOT PERFORMED.

| Seed | Initial BPB | PC BPB | BP BPB | PC ms/step | BP ms/step |
|---|---:|---:|---:|---:|---:|
| 11 | 8.025458 | 4.862120 | 4.277502 | 13.425 | 0.930 |
| 22 | 8.021599 | 4.885297 | 4.298419 | 12.988 | 0.935 |
| 33 | 8.024255 | 4.880821 | 4.251796 | 13.231 | 0.968 |
| 44 | 8.043402 | 4.860678 | 4.088163 | 13.464 | 1.025 |
| 55 | 8.006733 | 4.849890 | 4.166194 | 14.897 | 1.201 |
| Mean | 8.024289 | 4.867761 | 4.216415 | 13.601 | 1.012 |

PC learns in five of five seeds, but loses to BP in every seed (+0.651347 mean BPB; 13.44x slower). The tested configuration does not establish a competitive alternative. No post-result hyperparameter change. The CPU timing is a single interleaved run, not a portable hardware benchmark. PC uses a conservative per-layer capped SGD step whereas BP uses uncapped SGD; not a tuned optimizer comparison.

| Depth (linear maps) | PC explicit latent bytes | BP saved nonparameter storage bytes |
|---:|---:|---:|
| 2 | 350592 | 351132 |
| 4 | 375936 | 376476 |
| 8 | 426624 | 427164 |
| 16 | 528000 | 528540 |

Neither component is O(1) across depth. This probe is one representative shape, not five independently measured peaks; no activation-memory advantage established. Model has 64,096 parameters, zero added by trainer, no KV cache, no donor path. Exact CPU prefix comparisons passed on the exercised inputs (not the native 100-probe gate).

Train/test raw bytes: 393/186 (387/183 next-byte targets); no shared 32-byte windows between these two sets. SHA-256 of UTF-8 documents joined with one NUL delimiter: train `54d103d7a6b45d1bde3aa330d7e3c71ef7768dfb13db77772464c7171ba16aeb`; test `b8e2568f62a0dc242712b83fba35d2e5d8ce7272b7386401948e418c2b397f25`. These are authored prose samples, not a generalist corpus; excluded benchmark pack overlap not evaluated. Protocol was authored locally before smoke execution, not a committed native preregistration.

Repository custody: isolated standalone folder only. Observed branch starting SHA `99ea4ac12b893c68704bf0f57590d11c3f5955fb`, tree `6e797e9ec195a92f6f98cee10a5e4da0126ffe24`. No claim of acceptance on that tree or on a later commit.
