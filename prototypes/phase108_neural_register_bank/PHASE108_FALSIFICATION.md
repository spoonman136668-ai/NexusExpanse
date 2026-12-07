# Phase 108 — Gated neural register bank

Status: standalone engineering only; SCIENTIFIC UNVERIFIED; DEPLOYMENT NOT AUTHORIZED.

One shared bank at a selected causal hidden-state boundary, not one bank per layer.
Read S(t-1), add zero-initialized output projection, then write using original h(t).
Soft addressing and sigmoid gating implement the specified convex delta rule.
Optional per-stream boundary mask skips both read and write. State is caller-owned;
reset on stream start, never share across users, carry only across the same stream.
No changes to attention or existing KV; 512 floats = 2048 FP32 bytes/stream (1024
BF16 bytes). Training autograd and transient tensors are not O(1); inference state
is fixed under no_grad/inference_mode. A sequence scan uses the same recurrence
as streaming, not a parallel-prefix kernel. The output projection starts at zero;
writer gradients may initially be zero until the readout learns.
At d_model=768 there are 159888 parameters (0.13095% of 122.1M), below 610500.
No donor or tokenizer; inputs are hidden states of the existing raw-byte model.
Reference INT8 symmetric per-tensor weights/scales test exact serialized tensors,
repack, and restored outputs; not a test of the repository's native INT8 exporter.

## Frozen standalone diagnostic (not a scientific gate)
Run `python -m pytest -q -s` in this directory. Five seeds 108–112; two arms:
full causal attention vs same attention with registers, identical initial shared
weights, raw ASCII inputs, 32 AdamW updates, 12 x 24 train bytes per batch,
48 x 48 held-out diagnostic bytes per seed, disjoint RNG streams. Score state
(last a–d), parity (toggle t), running count modulo 8 (+); every position.
Report all three accuracies per arm and seed, parameter count and wall time.
No gain threshold for this smoke diagnostic; finite scores are engineering only.
Extra parameters and compute are confounded; not evidence of memory advantage.

## Prospective native falsification gate (not executed)
Before scored compute, owner must pin exact model/branch/tree, warm-start snapshot,
corpus manifests, native INT8 codec, runner, insertion site, seeds and budgets.
Use five seeds 108–112, same base weights, raw-byte inputs, train/eval examples,
optimizer, updates, and matched context/actions; additionally match train FLOPs
and parameter count with a nonrecurrent adapter control. Compare strongest
fully trained control, same full attention, plus register reset/shuffle/no-write
ablations. No donor calls. Independently generate held-out tasks and verify zero
shared 32-byte windows, including excluded benchmark packs per AGENTS.md.
Freeze test lengths, grammar, corpora, labels and compute budgets before execution.
State-tracking (including parity and running counter), bracket depth, and bounded
multi-step arithmetic: exact answer accuracy, separately by task and length.
Proposed gate: state tracking macro gain >= 5 percentage points vs strongest
control and bracket depth gain >= 5 points, both in >= 4/5 seeds; no arithmetic
accuracy regression > 1 point in any seed; report per-task paired differences,
all negatives and uncertainty. Arithmetic/formal training bytes <= 15% of total
actual UTF-8 bytes (not an accuracy target). Audit independently all five generalist
pillars; fw128 BPB delta <= +0.01 in every seed against warm-start base; no held-out
code, prose or non-math instruction BPB regression vs control. Retest retention,
unfamiliar longer sequences, and stream reset; improvement must vanish or diminish
under register ablation. Independent reproduction required before SCIENTIFIC_PASS.

Engineering gate: exact prefix logit drift 0.0 over native 100 probes, flag-off
bit parity, streaming <= 1e-5, native INT8 pack/save/load/repack and inference parity,
zero donor calls, unchanged attention KV bytes, fixed bank bytes, full final repo
regression on candidate SHA/platforms, GPU peak VRAM and throughput. Measure native
attention-only vs bank wall time at matched lengths. Do not claim speedup from
fixed memory. No deployment, release, main change or first-use training authorized.

## Observed standalone results
Linux CPU, PyTorch 2.10.0+cpu, pytest 9.0.2: 11 passed in 4.46 s.
Mean five-seed accuracy (plain / registers): state 54.6788% / 61.3542%,
parity 55.7986% / 55.2083%, count 40.9201% / 43.2378%.
Per-seed state/parity/count differences in percentage points (rounded):

| Seed | State | Parity | Counter |
| --- | ---: | ---: | ---: |
| 108 | +2.82 | -2.39 | +8.20 |
| 109 | +1.65 | -0.65 | +4.64 |
| 110 | +15.54 | +0.30 | +0.39 |
| 111 | +5.03 | +0.82 | -2.21 |
| 112 | +8.33 | -1.04 | +0.56 |

Toy parameter counts 11822 vs 18622; mean training/eval wall time 0.0492 s
vs 0.358 s (7.28x slower, CPU diagnostic only). Not compute/parameter matched;
parity regressed. The diagnostic is not a real-model BPB or reasoning test.
No native model, real attention KV cache, CUDA, or full repository regression
executed. Adapter causality and streaming tests do not establish native logits
or native KV integration. No production scientific gate or promotion passed.
