# Phase 110 — reversible residual transformer

**ENGINEERING:** standalone CPU reference only. **SCIENTIFIC:** UNVERIFIED.
**DEPLOYMENT:** not authorized or performed. This is not a production patch.

## Reproduce

From repository root, with PyTorch and pytest installed:

```sh
python -m pytest -q -s prototypes/phase110_reversible_transformer
```

Implementation: one autograd Function for the entire stack. Parameters are
explicit inputs; saved references are existing parameter storage. The only
forward-saved nonparameter tensor inside the stack is the terminal stream.
Backward reconstructs one layer at a time and calculates local VJPs. No
persistent additional KV state; ordinary-autograd and reversible paths share
weights and the exact same decoder. No donor implementation or tokenizer.
Only deterministic first-order FP32 training is supported; no dropout,
autocast, higher derivatives, shared parameters or mutation between forward
and backward. Reference positionwise kernels prioritize exact prefix parity
rather than speed. Roundoff accumulates on inversion; this is not an assertion
of bit-exact FP32 reconstruction. INT8 is per-tensor symmetric reference
snapshot/repack, not the production NexusExpanse codec or INT8 compute.

## Standalone evidence (CPU, PyTorch 2.10.0+cpu)

12 pytest cases passed. First run: 11 passed, 1 failed because unique storage
bytes have a fixed input-storage offset; corrected the test to require affine
linear growth while keeping exact constant reversible bytes and exact linear
ordinary logical count/bytes. Final gradient probes use unscaled random VJPs.

| L | Max abs gradient difference | Rev saved count | Rev bytes | Ordinary count | Ordinary logical bytes | Ordinary unique storage bytes |
|---|---:|---:|---:|---:|---:|---:|
|4|1.43051147e-6|1|896|448|43904|42560|
|8|2.38418579e-6|1|896|896|87808|84672|
|16|3.81469727e-6|1|896|1792|175616|168896|

Scope: forward-saved tensors in the coupling stack, batch=2, sequence=7,
width=16, FP32. Hooks exclude parameter-backed storages, report logical
bytes and deduplicated underlying storage bytes; not CUDA allocator peak,
not optimizer/gradient storage, not per-layer recomputation workspace.
Depth-independent activation retention does not imply depth-independent total
training memory. Attention scratch also scales with sequence length.

100 CPU prefix probes max 0.0; five streamed sequences max discrepancy 0.0;
KV bytes match analytical ordinary-coupling cache formula at every step;
INT8 snapshot and repack serialized bytes identical in this environment.
Five seeds, six SGD updates each, synthetic bytes, matched initialization:

| Seed | Reversible BPB | Ordinary coupling BPB | Difference |
|---|---:|---:|---:|
|11|8.545612918|8.545612918|0|
|23|8.195515403|8.195515403|0|
|37|8.599347177|8.599347177|0|
|53|8.428339324|8.428338636|+0.000000688|
|71|8.383142284|8.383142284|0|

## Proposed five-seed GPU falsification gate — NOT RUN

Freeze before scored compute, obtain separate owner authority, and commit a
manifest with baseline and candidate SHAs/trees, initial snapshots, exact
architecture/parameter counts, byte streams and split hashes, batch/sequence
length, dtype, optimizer, steps, RNG, device/driver/toolchain, code and runner
identity. Seeds 11, 23, 37, 53, 71. Reuse accepted 122.1M model only after
verifying exact source and shape; repository baseline can differ from prompt.
No training on holdouts. Verify zero shared 32-byte windows across train,
validation, anchor, and excluded benchmark streams. Actual UTF-8 math training
bytes / all training bytes <= 0.15, otherwise stop before compute.

Arms:
A. Accepted standard unsplit residual transformer (production control).
B. Split coupling transformer with ordinary autograd (architecture control).
C. Identical B weights/architecture with reversible autograd (candidate).
B/C use matched initialization, data ordering, optimizer and arithmetic;
A/B/C use matched training information, batch, step count, context, parameter
budget and tuning budget; declare any unavoidable mismatch before scoring.
Report A vs B architecture cost and B vs C mechanism cost separately. Do not
claim equal gradients between different architectures. Also report fixed wall
clock comparisons with preregistered budgets; no post-result tuning.

Proposed quantitative gates (not historical acceptance thresholds):

- B/C FP32 maximum absolute parameter/input gradient discrepancy <= 1e-4 at
  depths 4/8/16 and actual model shapes; relative errors and finite checks too.
- C saved activation count/bytes constant across depth; measure backward
  temporary workspace and allocated/reserved peak VRAM at same B/T/dtype.
- C/B median peak activation VRAM ratio <= 0.50, and total peak allocated VRAM
  lower than B and A. Measure activation memory separately from parameters,
  optimizer, gradients and allocator fragmentation; report peak reserved too.
- C/B median synchronized training step-time ratio <= 1.50, no seed > 1.75.
  Record warm-up, 30 timed steady steps per seed, full wall time and throughput.
  No equal-speed or 2x gain claim until actual evidence.
- Six separately scored held-out byte domains: prose/world knowledge,
  science, multilingual code, non-math instruction, verbal reasoning,
  bounded math/formal logic. Sum byte NLL / (byte count * ln(2)); report each
  seed, paired deltas, mean and uncertainty. No domain C/B or C/A mean
  degradation > +0.01 BPB; no mean degradation at all on code, prose or
  non-math instruction if aggregate improves (repository anti-drift rule).
  No seed fw128 drift > +0.01 vs accepted warm-start anchor; report fw192 too.
- Run five-pillar factual recall, code syntax/unit checks, instruction
  constraints, math/logic and epistemic calibration/abstention/Harbor-Bridge
  safety and regression suites. No regression on protected safety checks.
- Raw bytes 0..255, zero donor calls, zero additional persistent KV bytes,
  exact prefix parity across 100 production probes, stream <=1e-5, production
  INT8 codec exact repack/reload, flag-off baseline parity, mandatory full
  repository regression on candidate SHA/platforms and separate acceptance.
- Qualify actual BF16/mixed-precision reconstruction separately against FP32;
  unsupported until independently demonstrated. Abort on nonfinite values,
  numerical drift, mismatched custody, leakage, over-budget or OOM. Preserve
  all failures and consumed trials; no replay of uncertain first use.

Scientific success requires the preregistered memory/quality/time gates,
independent reproduction, and complete receipts. If C fails, retain A; if B
fails quality, architecture is not a drop-in replacement regardless of C/B
parity. No new controllers, external dependencies or paid services. No release,
main changes, production promotion or live GPU execution in this prototype.
