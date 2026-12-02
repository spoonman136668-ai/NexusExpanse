# Phase 58 function-preserving depth growth

Use `grow-snapshot --init-snapshot BASE --target-layers N --out GROWN` with a
native unified attention snapshot. `interleave` spreads added blocks across
the existing stack. `top` appends them and cycles through the original
parents. The receipt maps each new index to its parent and lists the
inserted indices. Existing layers, positional embeddings, readout and
serialized byte-runtime state are carried forward.

The new attention output and dense FFN output projections start at zero.
Monarch FFNs keep their input factor and zero their output factor and bias.
This gives an identity residual with a live gradient into the zero
projection on the first update. Grow depth is an integer above the source
depth within the supported archive byte budget. Fine-tuning with
`train --init-snapshot GROWN` infers the trained geometry. Omit
`--layers` when fine-tuning a grown depth outside the scratch depth choices.

Omit `--snapshot-quant` to retain the source codec. Explicit FP32, BF16 and
INT8 exports are available, together with source-matched legacy FP16.
For a precision change the receipt first compares growth with the parent in
the requested codec. It separately reports the logit difference relative
to the original precision. Quantization can change the original logits.
The growth proof includes causal streaming logits and BPB after restoring
the written format.

## Frozen CPU protocol

Freeze code, tests, this protocol and the harness in a child commit of
v3.15.0 before scoring seeds 7001–7005. Reuse the frozen Phase 29 FIT and
CHECK byte corpora with their disjoint 32-byte windows. All arms use
FP32 CPU dense byte attention, width 32, four heads, context 64, batch size
2 and AdamW at constant learning rate 0.003 with the native training loss
and gradient clip. Each seed fixes model initialization and training batch
order. Each trained arm sees the corresponding prefix of that same
byte-batch sequence. Score the same first 32 held blocks for all arms.

The 8-layer scratch arm trains for 32 updates. The growth arm trains the
4-layer parent for 32 updates, then grows to 8 layers and trains for 16
more updates using a fresh optimizer and the next 16 batches. The 4-layer
control continues the same parent and its optimizer for another 32
updates. Each arm uses 256 layer-passes at the same width and batch
geometry. The two stages of the growth arm each use 128 layer-passes.
This proxy matches layer-passes and their byte geometry. Timings and fixed
embedding/readout overhead can differ because the update counts differ.

For at least four seeds the grown arm must beat both controls on held BPB,
match its parent before stage two within 1e-6 across the held logits, and
have exactly equal step-zero held BPB. Also require 100 causal prefix
probes at 0.0 on each grown seed, exact INT8 archive replay and zero donor
forwards. Use the standalone 100-probe tool and controlled v3.15.0
comparisons for the existing ladder, perplexity, agent, verify and
generate CLI on the same input and Python hash seed. Normalize timing and
commit metadata only. Run bare offline pytest on the final audit commit.
Archive the first scored result, including any null or negative outcome.
During audit qualification the legacy parser test caught an expanded scratch
depth option. The audit commit restores the release parser choices and
exercises the grown snapshot through geometry inference. The scored model,
training loop, protocol and recorded negative outcome stay fixed.
