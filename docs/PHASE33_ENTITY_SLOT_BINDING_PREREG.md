# Phase 33 persistent entity slots CPU preregistration

Base is v2.10.0 at `3f66907608a5d17cef8569de8ac1152916f867e9`.
Freeze this protocol, code and tests in one direct child before scoring.
From the clean committed tree, run
`python benchmarks/phase33_entity_slot_binding.py --out /absolute/external/phase33.json`.
Use one CPU thread and deterministic PyTorch operations. Commit the observed
per-seed results including all failed checks.

## Fixed scientific comparison

- Compare 0 and 8 slots for seeds 4401–4405. Both arms have identical initialized
  shared weights in a width-32, two-layer, four-head dense attention backbone
  with an untied byte readout and 80-byte context. Slot readout starts at zero.
- Per seed, generate 96 FIT and 32 CHECK records with independent random
  generators seeded at seed+10000 and seed+20000. Randomly order four similar
  entity declarations encoding one attribute and one directed relationship
  each. Insert a 10-byte distractor, swap the complete attribute and relationship
  records of two named entities, insert an 18-byte distractor, then query one
  of those two entities. The held-out targets are the one-byte post-swap
  attribute and one-byte relationship destination. Require disjoint prompt
  identities across FIT and CHECK.
- Optimize both arms for 96 updates of four randomly selected FIT rows per
  step with AdamW at 0.003 and gradient norm clipped to 1.0. Use the same
  seed-matched minibatch draws. The loss is 30% whole-record next-byte
  cross-entropy and 70% mean cross-entropy on the two final answer bytes.
- Evaluate both FP32 exports on CHECK. Teacher-force the true first answer
  byte when scoring the relationship. Pass the capability check if slots
  strictly improve pooled target-answer BPB in at least four of five seeds.
  Also report attribute and relationship BPB separately.
- Inspect the INT8 slots archive on the first eight CHECK prompts in each
  seed. Require at least two different winning slots across the declaration
  name bytes of at least one inspected prompt in each seed and finite
  pairwise weights on every inspected prompt. This measures occupancy and
  gates, with no assumption that a slot has a human semantic label.

## Required engineering checks

- For each seed compare exact full prefill, scalar and three-candidate cache
  logits from the same INT8 archive. Prefill an 80-byte context to within two
  bytes of capacity, then advance all candidates eight observed bytes over
  rollover. Match independent full forward on the current attention window,
  initialized with the slots obtained by consuming all earlier bytes.
- Restore the exported INT8 model exactly and require `verify` PASS. Run 20
  rejected-future perturbation comparisons per seed, checking both mutated
  suffixes against the isolated prefix, and require exactly 0.0 maximum
  difference. Require zero donor forwards.
- For seed 4401 compare whole and two-slice native CLI training runs with
  32-byte context, two epochs, two steps per epoch, batch one and eight slots.
  Require byte-identical epoch checkpoints, exported INT8 archives and
  matching final neural state hashes and cold verification.
- Compare v2.10.0 with zero-slot default FP32, FP16 and INT8 archive hashes and
  all non-timing generation and batched search fields. Require exact equality.
  Run the full bare offline pytest suite for engineering qualification.

## Usage and state semantics

```sh
python -m nexus_expanse.cli train --train-file fit.bin --eval-file check.bin \
  --directory run --entity-slots 8 --save-snapshot slots.pt --snapshot-quant int8
python -m nexus_expanse.cli inspect-slots --snapshot slots.pt --prompt 'EA:u>B; EB:v>A;'
```

The training flag accepts 0, 4, 8 and 16 on attention backbones. New training
defaults to 0. A warm start infers the archived count unless explicitly
provided. A zero-slot attention archive can initialize newly enabled slots.
Each independently batched training record starts with empty slots. Unified
runtime archives carry the selected architecture and its per-stream state.
Enabled slots consume every byte and persist across attention-window rollover
and archive reload. Resetting the stream clears the slot state.

Each query scores learned, content-conditioned prototypes. A byte-dependent
carry gate mixes the competitive binding with its previous route. The winning
routes share a byte-dependent write, and normalized contents determine a
directed, diagonal-masked relationship mixture. A small gated message update
exchanges information among slots, then the query-weighted readout adds
context before the final normalization. Each enabled candidate lane forks
the prefilled state and advances with the scalar cache geometry for exact
logit parity.

Inspection starts from the archived state and reports winning slots,
highest-binding raw spans and changes in slot contents 8, 32 and 128 bytes
later, clipped to the end of the supplied prompt. It also returns the final
relationship matrix and its highest-weight edges. Spans and persistence
measure the implemented state, so the same fields are available on arbitrary
observed text.
