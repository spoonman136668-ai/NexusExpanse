# Phase 59 selective byte loss and fused AdamW

`train --loss-top-k-frac FRACTION` selects the highest-loss valid target bytes
per sample with a count of ceil(fraction × valid bytes). Exact ties favor
earlier positions. Padding is excluded. With gradient accumulation, the
selected byte count normalizes all microbatches in the optimizer step.
VICReg still sees all valid inputs. Validation uses the full objective.

`train --fused-adamw` enables native PyTorch fusion for AdamW parameters on
CUDA, including the AdamW part of a Muon run. CPU runs print a warning on
stderr and use standard AdamW. Checkpoint identity records the enabled
objective and requested/effective fusion setting where applicable. Both
flags default to the released behavior.

## Frozen CPU protocol

Freeze source, tests, this protocol and the comparator in a direct child of
v3.15.0 before scoring seeds 7101–7105. Generate 512 training and 96 held
records from distinct IDs. Each record has 32 bytes of repetitive header
and 32 bytes of a fixed-width structured fact carrying two operands, their
sum, and a derived label. Complete records are contiguous and each causal
training sample advances by one 64-byte record. Evaluate the first 32 held
records. Informative BPB counts target offsets 32–63 of each record. Overall
BPB counts all 64 targets, including the first byte of the next record.

Use the production CPU FP32 training path with a native dense byte attention
model, width 32, context 64, four heads, two layers, four samples per batch,
AdamW at its default constant rate, and two epochs of 64 steps. Keep all data
and optimizer steps matched. Compare 1.0 against 0.6 with arm order alternating
by seed parity. Score the final FP32 weights with the common full-window
evaluation loss. Time each training forward, loss calculation and optimizer
update on the same CPU, excluding setup, batch creation, checkpoint writes
and evaluation. Compare mean wall time per step.

A seed passes only with lower informative BPB, overall BPB delta at most
+0.02 and mean step-wall ratio at most 1.10. Require four of five such
seeds. Require no parameter increase, 100 exact causal prefix probes per
seed, exact cold resume and INT8 replay, and zero donor forwards. Also
require the standalone 100-probe check and exact flag-off parity against
clean v3.15.0 for both optimizers. Compare chronological and final checkpoint
bytes, INT8 archive bytes, native receipts, CLI output and eval-ladder ledger
holding Python hash seed constant and normalizing run metadata, timing,
commit and checkout path. Run bare offline pytest on the final audit commit.
Archive the scored result without adjusting thresholds or discarding negative
outcomes.
