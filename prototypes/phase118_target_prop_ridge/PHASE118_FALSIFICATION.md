# Phase 118 — Difference target propagation + local ridge

Status before scored standalone smoke: **SCIENTIFIC UNVERIFIED**. No native first-use authorization or native checkpoint. This local protocol is frozen before the CPU run; it is not a committed native preregistration.

## Frozen CPU smoke

- Same 4-byte causal context, width 48, depth 3 raw-byte MLP; same per-seed initialization, document order and 96 updates per arm. Seeds 11,22,33,44,55. Same Phase 115 authored UTF-8 train/holdout corpus, plus separate prose anchor proxy. No tokenizer, teacher, math documents, or external dataset. Exact 32-byte window disjointness across these splits; external benchmark packs unavailable.
- Arms: DTP+Ridge (inverse ridge 0.1, forward ridge 1.0, noise 0.05, target step 0.5, update interpolation 0.5), standard global backprop SGD 0.5, port of Phase 115 PC (20 relaxation iterations, latent LR 0.25, local weight LR 0.5 with analytic cap). Phase 115 source: https://github.com/spoonman136668-ai/NexusExpanse/blob/075ca92db12d53ca6178a8f425ffe0d60d9aad53/prototypes/phase115_predictive_coding/predictive_coding_trainer.py. Comparator port shares features and training logits, preserves update rules and final energy calculation; not a byte-identical import. No hyperparameter search or post-result tuning.
- Engineering smoke threshold: all five DTP seeds finite and held-out BPB below 8 (uniform byte predictor) AND below own initialization; inverse reconstruction on independently sampled clean hidden states better than constant mean baseline. This is not a claim of useful generalization or relative benefit. Report all seeds even if negative. A scientific negative is not an engineering defect by itself.
- Timing: single-thread CPU, wall-clock average per complete training update, rotated arm order; includes inverse fitting, solves, and PC relaxation. Not FLOP matched. Memory: unique retained storage at credit-assignment boundary, depth sweep 2/4/8/16; BP saved tensor storage, PC relaxed state, DTP state+targets, and DTP inverse coefficient storage separately. These are different retained components, not equivalent peak activation or RSS measurements; solver FP64 design/Gram/factorization, transient activations and gradients are excluded. No GPU memory inference.

## Native falsification gate — not run

Before native compute: owner-approved immutable preregistration on exact candidate SHA/tree, manifest of warm-start checkpoint and byte corpora; exclude all heldout/anchor/official packs at 32-byte-window level; actual UTF-8 math/formal bytes / all train bytes <= 0.15. Same starting model, upper layers, data order, byte budgets, five seeds and hardware for global BP, DTP+ridge, PC. Match total elapsed compute and separately examples/updates; include adequately trained and independently validation-tuned strongest controls. Keep holdouts sealed until final evaluation. Include inverse-free direct ridge, frozen/random inverse, ordinary target propagation without difference correction, and readout-only ridge ablations. Track full model and inverse/solve memory, synchronized wall-clock throughput, actual CPU/GPU peak allocation, all added state, and exact native prefix/INT8/zero-donor tests.

Proposed promotion threshold (must be frozen and owner approved before native first-use): DTP held-out aggregate BPB improves by >=0.02 over strongest matched control on every seed; paired mean improvement >=0.02 with independent reproduction. No regression on held-out prose, multi-language code, non-math instruction/verbal reasoning, math/formal logic, or epistemic/safety pillars. Each seed fw128 <= +0.01 BPB versus warm-start anchor, math_share <=15%, exact prefix discrepancy 0 across 100 probes, native INT8 repack/reload parity, zero inference params and KV growth, donor calls zero. Resource benefit target: >=2x lower peak training activation allocation or >=2x throughput at matched quality; report both even if negative. No transfer, retention or biological plausibility claim from tiny CPU smoke. Stop on first guard failure; retain all consumed trials; no tuning on test set or replay of native trial. Depth scaling is expected O(L) for stored targets/states, not O(1).

## Scope and decisions

The inverse learns denoising reconstruction of hidden preactivations, not the fixed raw-byte feature input; the first forward layer receives a target but does not propagate into bytes. Top logits use the local one-hot minus probability correction rather than hard one-hot logits. Inverses are affine, trained on clean and noisy pairs, refit per update, not registered on the model. Forward updates are residual ridge solves with penalized bias. FP64 solve can dominate memory and time. Native fw128, native codec, full regression, inference VRAM and speed are not established by the standalone harness.

## Recorded standalone CPU outcome

ENGINEERING PASS: 16/16 pytest checks, 10.98 seconds, PyTorch 2.10.0+cpu, one intra-op thread. SCIENTIFIC UNVERIFIED (relative superiority failed in all five seeds). DEPLOYMENT NOT RUN.

Source branch baseline `075ca92db12d53ca6178a8f425ffe0d60d9aad53`, tree `8e53f1d2fe1b4c056eccb7d7cd53ed60ee12b2dc`. Native regression/runner/CI not executed; no native checkpoint or acceptance.

Frozen pre-run SHA-256: `target_prop_ridge.py` `9d2dc5b3a1a080780e4481166f0d2b7cc7a04fce677350b18b18aee9c6b40469`; `test_target_prop_ridge.py` `8f05033bbd00f272390ba409e5ae1f24da0223146a090b2ab1482a360debd647`; original protocol `9922e49fccfd74b593e984a567deedaa501dca9ca50ee393f90d8580bca76a2d`.

Corpus manifest (JSON serialization as implemented):

```json
{
  "train": {
    "bytes": 393,
    "sha256": "7413502c1eca27143b38269694e4d1a3e1b57c56bd95a4e11ebc9fe96b8cd14d"
  },
  "heldout": {
    "bytes": 186,
    "sha256": "d96c8036897548f469115ea1aafaed442d847e48cdca6a1624b8d9496373a62c"
  },
  "anchor_proxy": {
    "bytes": 162,
    "sha256": "20fede6f47333c40fe040e540b7bf844f1768b6a81837f107b86536dcc3ec0de"
  }
}
```

| Seed | Initial BPB | DTP BPB | BP BPB | PC BPB | DTP ms | BP ms | PC ms | DTP anchor proxy delta |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 8.025458 | 4.732851 | 4.277502 | 4.862120 | 3.426733 | 1.058533 | 13.476792 | -2.296521 |
| 22 | 8.021599 | 4.746109 | 4.298419 | 4.885297 | 3.247302 | 0.954632 | 12.896520 | -2.282240 |
| 33 | 8.024255 | 4.752417 | 4.251796 | 4.880821 | 3.666296 | 1.151695 | 13.547954 | -2.266902 |
| 44 | 8.043402 | 4.684406 | 4.088163 | 4.860678 | 3.436987 | 1.012254 | 13.236877 | -2.285415 |
| 55 | 8.006733 | 4.756962 | 4.166194 | 4.849890 | 3.341114 | 0.967442 | 12.905790 | -2.250133 |
| Mean | 8.024289 | 4.734549 | 4.216415 | 4.867761 | 3.423686 | 1.028911 | 13.212787 | -2.276243 |

| Depth | DTP retained B | DTP inverse B | PC retained B | BP saved B |
|---:|---:|---:|---:|---:|
| 2 | 430848 | 49344 | 350592 | 351132 |
| 4 | 481536 | 68160 | 375936 | 376476 |
| 8 | 582912 | 105792 | 426624 | 427164 |
| 16 | 785664 | 181056 | 528000 | 528540 |

DTP beats chance and PC on all seeds, but loses to BP on all seeds. It is slower than BP and retains more measured state; ridge workspace is not measured. Anchor proxy improves from random initialization, not evidence of fw128 retention. Training math share is 0% by authored document category. Native fw128, peak VRAM, generalist pillars, and compute-matched controls remain unverified. No hyperparameter tuning after results.

Reproduce from this directory: `python -m pytest -q -s` or `python target_prop_ridge.py`. Runtime dependencies PyTorch; pytest for tests.
