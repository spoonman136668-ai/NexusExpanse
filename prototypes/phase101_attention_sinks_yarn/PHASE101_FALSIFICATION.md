# Phase 101 — attention sinks + YaRN: prospective falsification contract

Status: standalone engineering prototype only; no Nexus weights, trained model,
GPU run, deployment, or measured language-model gain. Base source inspected:
`6add32128306c4bfed0f84473e002e57605a5d7b` (main), tree
`24f996959a4ca092b942113bae9116fdc3ada3ff`. Respect AGENTS.md. Run standalone:

```sh
python -m pytest -q prototypes/phase101_attention_sinks_yarn/test_attention_sinks_yarn.py
```

## Mechanism and scope

Input is already-projected [batch, heads, time, head_dim] Q/K/V; no tokenizer,
LM head or donor. Four position-invariant learned K/V slots per layer, shared
across KV heads. Distinct small random K initialization breaks slot symmetry;
V starts at zero. Slots are parameters, never stored or evicted in the real
byte KV cache. GQA is supported by repeating KV heads in the reference path.
They are not compressed prompt memory; an evicted byte is not recoverable merely
because sinks remain. Explicit retention masks preserve absolute positions.

For rotary pair j, f_j = theta^(-2j/D). YaRN blends f_j and f_j/F across a
linear pair-index ramp bounded by the 32- and 1-rotation correction indices
at original context 2048; faster frequencies remain unscaled, slower ones
stretch by F. Scale is fixed for the cache lifetime, never derived from future
sequence length. Multiply all dot products by (1+0.1 ln F)^2/sqrt(D), including
virtual sink logits; no rotary transform of sink K. This is an explicit
full-head temperature convention. Interleaved rotary pairs; integration must
match the base checkpoint's convention. CLI helper: --attention-sinks,
--yarn-scale F, --yarn-orig-ctx 2048. F=1, sinks=0 dispatches directly to the
original attention callable, without rebuilding its cache. No new RoPE params.

Budget: 8*sum(layer head_dim). At 16 layers, D=64, 8,192 parameters (0.00671%
of 122.1M), below 61,050; actual layer geometry must be checked before native
integration. Independent full-width sinks could exceed the cap. Persistent
sink weights are extra storage, not extra sequence-dependent cache bytes.
Concatenation and repeated heads add transient scratch and attention work.
Reference row-wise attention prioritizes reproducibility, not GPU throughput;
not a fused kernel and not a demonstrated 200 B/s decoder. Absolute positions
are stored in the reference cache; native metadata overhead must be measured.
Canonical P101 little-endian INT8 payload stores two per-bank power-of-two FP32
scales and signed INT8 weights; decode/repack must match bytes. This does not
qualify the production Nexus INT8 checkpoint or preserve prequantization logits.

## Frozen scientific proposal (not executed)

Hypothesis: at matched training bytes and compute budget, sinks+YaRN improve
unfamiliar long-byte retrieval relative to both strong controls without harming
short-context generalist BPB, calibration, or code. Falsify if any hard gate
fails. No selection of successful seeds or scales after seeing results.

* Seeds: 101, 102, 103, 104, 105. Arms A standard RoPE (F=1, no sinks),
  B YaRN only, C four sinks + YaRN. B/C F=8 fixed throughout, original ctx=2048.
  Optional F=4 sensitivity is a separate exploratory run, never pooled.
* Evaluate all arms at 2048, 4096, 8192, 16384 raw bytes with identical inputs,
  absolute positions, byte targets, precision, decoding and scoring protocol.
  Run both full-history and matched sliding-window/gist policies; report them
  separately. Full-history is primary. No oracle retention or injected keys.
* Warm-start identical accepted snapshot, identical trainable base parameters,
  optimizer, training order, splits, schedule and byte budget. Only C adds sink
  parameters. No donor execution. Match total FLOP/wall budget as closely as
  feasible, disclose actual differences; additionally report equal-byte and
  equal-compute comparisons. Freeze exact optimizer, steps, FLOP/time/VRAM cap,
  snapshot and corpus/eval SHA-256s in a signed run manifest BEFORE first use.
  Missing manifest/authority or unmatched controls = BLOCKED, not a trial.
* Independently held-out five pillars: world knowledge/prose, multi-language
  code, non-math instruction/reasoning, bounded math/formal logic, and
  epistemic calibration/abstention/Harbor-Bridge. Math UTF-8 training byte share
  <=0.15; no benchmark contamination; exact 0 shared 32-byte windows between
  train/eval/anchor and excluded benchmark packs. Freeze retrieval generator,
  seed splits and independent scoring before training; use random byte payloads,
  distractors, multiple distances, unfamiliar compositions and negative prompts.
* Primary metric: exact payload recall at 8192 and 16384; C must exceed BOTH A
  and B by >=5 percentage points on paired five-seed mean at each length, and
  win against both on >=4/5 seeds at each length. Report all seeds and paired
  differences; independent reproduction of the frozen result required. At
  2048/4096, C recall may fall by at most 1 percentage point vs either control.
* Natural held-out BPB (per byte, perplexity=2^BPB): C no worse than either
  control by >0.01 BPB at any length on aggregate. fw128 <= +0.01 BPB vs original
  warm start for every seed; independently no code/prose/non-math instruction
  BPB regression against the stronger control (as required by AGENTS.md).
  Report fw192 separately; no epistemic/safety regression. No math-only pass.
* Engineering gates: actual parameter delta <=61,050; donor_forward_calls=0;
  exact prefix logit discrepancy 0.0 over >=100 native probes; flag-off native
  bit parity; parallel/streaming maximum absolute error <=1e-5 in FP32 on same
  backend, report BF16 independently; exact packed INT8 checkpoint/repack and
  restored output parity; sinks survive eviction. Full mandatory native offline
  regression on exact SHA/tree and required platforms, then build. Measure
  2K/4K/8K/16K peak VRAM, bytes/s, KV bytes and transient buffers; OOM = failure,
  no silent truncation. Record hardware, torch version and scoring mode.
* Fail closed on any invariant, seed/custody/holdout mismatch or budget overrun.
  Preserve negatives and consumed seeds; do not rerun a failed trial under a
  changed protocol. No production deployment or main mutation authorized here.

## What standalone tests actually establish

CPU FP32 reference attention prefix and streaming/chunk comparisons, original
backend bypass, sink gradients and retention, frequency bands and budget,
INT8 bank round-trip, and synthetic 256-way byte recall at 2K/4K/8K/16K. The
synthetic fixture constructs a phase-aligned target key and fixed bit-coded
value; no trained model and no evidence of extrapolation improvement. Removing
the target value yields zero retrieval signal. The fixture is a mechanics
sanity check only, not the prospective scientific experiment above.

Reference: Peng et al., YaRN: Efficient Context Window Extension of Large
Language Models (ICLR 2024), https://arxiv.org/abs/2309.00071 ; formula convention
also documented at https://huggingface.co/docs/transformers/internal/rope_utils .

## Standalone engineering verification — 2026-12-07

- Source commit: `40c61ca532df0afda097952cbe11a18021ea3b75`.
- Source tree: `0b5feaf3dd6f10e5cabe6717d2fb31ce0e258981`.
- Tested implementation Git blob: `2c2219776bf6a7078f75cc657411bc3a77f2b65d`.
- Tested suite Git blob: `afa6139125312251aa495358767e7c32d9d4883d`.
- Both local files independently matched these Git blob hashes before execution.
- Environment: isolated Linux CPU container, PyTorch 2.10.0+cpu, pytest 9.0.2.
- Command (from the Phase 101 directory): `python -m pytest -q --disable-warnings`.
- Observed output: `39 passed in 7.39s` (exit 0).
- ENGINEERING: PASS, standalone CPU suite only; not a native integration or CI result.
- SCIENTIFIC: UNVERIFIED; no trained-model evaluation, extrapolation gain,
  fw128 result, or GPU throughput established.
- DEPLOYMENT: NOT EXECUTED. Full native regression/build and GPU qualification remain outstanding.

This receipt records a newly executed standalone run. The earlier publication
did not have an independently observed pytest execution in the conversation;
do not treat its reported pass as a separate run or independent reproduction.
