# Phase 88 warm-anchored cooldown EMA CPU gate

Base main and annotated v3.16.0 resolve to
6add32128306c4bfed0f84473e002e57605a5d7b. Freeze source, tests and the
PHASE88_CORPUS_MANIFEST.json before scoring seeds 10001–10005.

Both arms use 160 AdamW updates, LR .002, decay .01, clip 1.0, identical
initial weights and ordered batches. Geometry is width 64, four layers,
four heads, dense FFN multiplier two, context 48, tied readout, no dropout.
Each update has 8 prose, 5 code, 4 instruction and 3 math windows, so math
is exactly 15% of raw input and target bytes. Evaluation uses 40 independent
held-out windows with the same proportions. Use the deterministic Phase 84
synthetic streams and frozen manifest with zero shared train/held-out
32-byte windows and zero overlap with the checked-in Phase 30 exclusion
fixture. Authentic fw128/fw192 and unavailable full exclusion packs remain
unverified.

Control evaluates AdamW final-step weights. Treatment uses the exact same
live training trajectory with EMA decay .99, start fraction .5. After
completed optimizer update 80, initialize FP32 shadows by cloning current
trainable floating parameters. Apply the constant multiply/add recurrence
after updates 81–160. Report identical live final weight hashes between
arms, then score the control final weights and treatment EMA weights.
Run control first on odd seeds and treatment first on even seeds.
A start fraction zero anchors after the first completed update; a start
fraction one anchors at the final update. Buffers and frozen parameters
retain their live values. Before anchoring, apply leaves live weights alone.
Keep the legacy ParameterEMA helper ramp for callers that omit start_step.
Native train uses the new warm-anchored mode.

Persist steps, schedule, and shadows in training checkpoints. Verify exact
live weights, AdamW state and EMA shadows after restoring the update-80
checkpoint and replaying the final 80 updates for each arm. These verification
updates are excluded from scored/timed training and performed for both arms.
The native CLI also verifies resume before the anchor and export after it,
including --resume, --until-complete, checkpoint pruning, gradient
accumulation/checkpointing, cosine scheduling and VICReg.

Require aggregate BPB wins on >=4/5 seeds and protected prose/code/instruction
delta <=+.01 BPB on >=4/5 seeds. Report joint and stricter zero-regression
counts. Require zero inference parameters and KV delta, exact resume,
100 exact prefix probes per exported arm, exact INT8 repack/replay,
the standalone 100-probe script and bare offline pytest with zero warnings.
Require mean CPU update ratio <=1.05. Timing includes optimizer work and
EMA maintenance/initialization, excludes data-row selection, setup, scoring,
export and resume verification. Also report decode timing as a diagnostic.
Inference uses identical schemas and operations, with structural ratio 1.00.
BoundaryKVCache is absent on main and will be qualified separately at the
pinned Phase 81 implementation with this training-only average helper.
GPU/122M deployment remains UNVERIFIED.
