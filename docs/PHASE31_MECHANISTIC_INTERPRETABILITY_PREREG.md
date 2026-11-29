# Phase 31 mechanistic interpretability CPU preregistration

Base is annotated v2.8.0 at `ee27cc887a8d2e9763eb298cd809d0d83ebe4c51`.
The original protocol, code and tests were frozen directly on v2.8.0 at
`7d653f6945add2a18b92211145a11177e089aadc` before the first scoring run.
The standalone skill adapter and its integration test freeze in this follow-up
before qualification. Repeat the same five seeds, thresholds, fixture and score
calculations from this clean commit with
`python benchmarks/phase31_mechanistic_interpretability.py --out /absolute/external/phase31.json`.
Publish all five results and retain the original run's result. Use one CPU
thread and deterministic PyTorch operations.

## Fixed fixture and acceptance

- Seeds 4201 through 4205 specify initialization of a two-layer, four-head,
  width-32 dense attention core with untied readout and a 32-byte context.
  For each seed, a separate Python `random.Random(seed)` produces 2,048 FIT
  bytes followed by 1,024 CHECK bytes. A further FP32 copy of the model receives
  16 AdamW next-byte training steps at LR 0.003, one contiguous 32-byte context
  per step, using only FIT. Export the untrained model as INT8 for concept and
  trace analysis. Compare the original and trained models in FP32 for drift.
- Fit 24 sparse features with K=4, 300 seed-matched Adam steps at LR 0.012,
  and 32-byte independent windows. Test on CHECK. Require strictly lower
  reconstruction MSE than the FIT-mean predictor, at most 5% dead latents on
  CHECK and exactly four nonzero latents on every row in all five seeds.
- Trace the first 24 CHECK bytes with always-wake and episodic bypass. Rank
  active SAE features by absolute signed direct attribution and remove the
  top feature's decoded residual vector. Remove one uniformly sampled other
  active feature in the control replay, using the model seed. Measure both
  raw neural target-logit and final log-probability deltas for the original
  top byte. A win requires a strictly larger absolute **raw neural logit**
  shift for the top feature. Require at least four wins. The unpatched trace
  must match the exact native target probability and its DLA sum must agree
  with the raw target logit within 1e-5 on every seed.
- Require identical-snapshot total Frobenius delta and peak singular delta
  of exactly 0.0 and layer CKA of exactly 1.0. Require the trained pair to
  have strictly positive total weight delta and finite layerwise CKA.
- Run 20 exact causal prefix comparisons per seed. Compare both random
  suffix continuations with the isolated 11-byte prefix at every layer.
  Require exactly 0.0 maximum difference across all 100 comparisons, exact
  INT8 state and probability replay, and zero donor forwards.
- Bare offline `pytest -q` qualifies engineering. It includes native
  backbone parity, SHA binding, memory attribution, and drift integration.

An attribution win measures this fixed small fixture. Interpretability,
generalization and retention on larger models require separate evidence.

## Diagnostic semantics

Fit or inspect a concept dictionary with:

```sh
python -m nexus_expanse.cli fit-sae --snapshot model.pt --corpus fit.bin --out model.sae.pt
python -m nexus_expanse.cli inspect-concepts --snapshot model.pt --sae model.sae.pt --corpus check.bin
```

The CLI accepts verified unified snapshots and standalone skill archives.
The artifact binds the exact parent snapshot bytes and FIT corpus SHA-256.
Layer indices are zero-based and default to the final pre-normalization layer.
SAE spans end at the activating byte and stop at the current context window
boundary. Nonprinting codepoints in previews are escaped. The encoder selects
K stable preactivation ranks and uses positive softplus values on those K
positions. CPU diagnostics accept raw corpora up to 16,384 bytes.

```sh
python -m nexus_expanse.cli trace-decision --snapshot model.pt --prompt 'example' --sae model.sae.pt
python -m nexus_expanse.cli diff-snapshots --before a.pt --after b.pt --eval-file check.bin
```

Decision tracing preserves the saved cursor, patch reader and fixed episodic
state. It supports raw bytes via `--prompt-hex` and the same optional SSD
engram arguments as generation. Neural DLA projects residual contributions
through the target readout with the baseline final LayerNorm scale fixed.
Each attention head, MLP and recurrent block is identified by layer.
Episodic and engram effects use sequential target log-probability deltas
of the actual probability mixtures. Their standalone ablations remove the
corresponding expert. Neural ablations remove a single residual contribution
at the final processed byte with all subsequent computation replayed.
An SAE feature ablation removes its decoded vector and preserves the
reconstruction error. If fewer than two SAE features are active, the trace
selects across removable neural components. A sleeping patch reader omits
neural attribution and can compare its active memory experts. Standalone
skills use their native readout on the last context window. An archived
static byte prior appears as its own mixture attribution and ablation.

The snapshot diff requires matching archive architectures and computes
Frobenius norms on stored model parameters and spectral norms on matrices,
including the effective operators of Monarch factor pairs and corrected linear layers. Hidden metrics
use centered pre-normalization residuals with effective rank computed
from covariance eigenvalues and CKA computed from hidden cross-covariance.
A default fixed byte probe is used when no evaluation file is supplied.
Identical states receive CKA 1.0. A zero-variance nonidentical comparison has
CKA 0.0 by convention.
