# Phase 96–97 development preregistration

Custody: fresh isolated branch from f2be574d721b4e677d3d2fe2eeaa585c3e0ef032.
No release, protected ref, existing phase branch, or old evidence may be changed.
Mind-Palace is external review tracking only.

Pre-phase checklist (CPU development, no scientific compute dispatched):
- Generalist: no LM training corpus is introduced. Critic trace ingestion measures
  actual UTF-8 byte counts, fails above 15% math, and firewalls held-out windows.
  Scientific promotion requires independent five-pillar held-out measurements.
- Hardware/bloat: raw byte IDs 0..255, no donor execution; detached 1024->128->1
  critic has 131329 parameters, no LM parameters or KV entries are added.
  RTX 5070 Ti BF16/INT8 and memory qualification remain UNVERIFIED on CPU.
- Regression: run full pytest with warnings as errors, both 100-seed prefix
  probes, snapshot INT8/Fast-KV/BoundaryKV tests, and feature-off parity checks.
  Required maximum prefix discrepancy is exactly 0.0, not a tolerance.
- Arms: baseline, sandbox only, critic only, combined. Five seeds (0..4).
  Scientific gate requires frozen train/calibration/eval and fw128/fw192 snapshot
  SHA-256 manifests before scored compute. No corpus/snapshot is supplied, so
  scientific gates are REVIEW_PENDING; random fixtures are engineering only.
- Provenance: record source SHA and command/output digests, separate ENGINEERING,
  SCIENTIFIC/GATE and DEPLOYMENT. No capability or deployment claim from CPU tests.

Thresholds: <=+0.01 fw128 BPB drift; no prose, instruction or code regression;
math bytes <=15%; donor_forward_calls=0; exact flag-off logits/INT8/cache replay;
100/100 exact causal probes. Sandbox must fail closed without Linux x86-64,
libseccomp, resource caps or filter installation. Wall time <=2s, address space
<=128MiB, combined output <=2048 bytes. Critic training only updates its own
parameters; selection and calibration never backpropagate into the base LM.

## Usage and interpretation

Generation: `python -m nexus_expanse.cli generate --snapshot MODEL.pt
--prompt-text 'check this' --sandbox-verify --sandbox-max-rounds 3`.
Only one complete `<check>...</check>` block executes; plain output does not.
Results contain hex-encoded output, preventing protocol injection. Unsupported
platforms or filter setup failures reject the check; they never fall back to exec.
AST syntax deliberately excludes imports, attributes, functions, and arbitrary calls.

Head training: `python -m nexus_expanse.cli train-critic --train-critic-only
--snapshot MODEL.pt --traces TRAIN.jsonl --calibration-traces CAL.jsonl
--exclude-file HELDOUT.bin --out ../nexus_out/critic.pt`.
Each row contains `trace_hex`, boolean `passed`, and a five-pillar `domain`.
Each partition requires both labels; calibration and training windows cannot overlap.
The head artifact is INT8 and SHA-256-bound to the exact parent snapshot.
Select using `generate ... --value-critic --critic ../nexus_out/critic.pt --best-of-n 4`.
The existing snapshot format and all base/cache modules are untouched.
Temperature defaults to 1; calibration only reads separate detached hidden rows.

Run GPU engineering qualification with
`python scripts/qualify_phase96_97_gpu.py --out ../nexus_out/phase96-97-gpu.json`.
The CPU option records development evidence and leaves GPU deployment UNVERIFIED.
No real held-out BPB, critic accuracy, sandbox security certification, or capability
improvement is inferred from random/fixture tests. Prefix probes cover baseline,
boundary, and narrow boundary configurations, each with 100 exact probes.

The Phase 71 receipt used PyTorch 2.10.0+cpu / Python 3.12. The first run on
PyTorch 2.15.0 passed 1220 tests but failed two legacy fixture loads because
that version routes `.safetensors` filenames to a different deserializer.
Qualification uses the recorded 2.10 runtime. The negative run is preserved
in the receipt; existing assimilation fixtures and runtime loaders are unchanged.
The qualification runner writes live command logs outside the checkout.
