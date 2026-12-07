# Phase 99 — Raw-byte pointer-generator copy gate

Status: **standalone engineering PASS; synthetic gain gate FAIL; NexusExpanse scientific and deployment qualification UNVERIFIED.** Do not promote this prototype. No changes to the repository, base model, or checkpoints were made.

## Interface and invariants

The module consumes existing causal attention weights `[B,Q,K]`, aligned raw byte IDs `[B,K]`, final hidden states `[B,Q,D]`, and LM logits `[B,Q,256]`. Average existing attention heads upstream if necessary. `query_start` denotes the first query's absolute position **within the supplied key sequence**; each query predicts the next byte, not its current input. For sliding windows or sparse boundary-selective attention, the caller must supply an explicit correct mapping to contiguous visible raw byte positions or reject integration. This prototype does not invent mappings from boundary summaries to bytes.

`P_copy` masks positions after the query and scatter-adds nonnegative attention weights by byte ID; repeated bytes accumulate. Zero visible mass falls back to the LM. FP32 aggregation and stable log-space mixing avoid BF16 underflow in the gate. Enabled mode returns FP32 log probabilities (use `F.nll_loss` for next-byte training); disabled mode returns the original logits object without reading optional inputs. Gate initialization: zero weight, bias -2. No reference/teacher model or donor calls exist in this module. Canonical INT8 weights and bias use separate power-of-two FP32 scales; exactness means identical quantized payload and restored output, not lossless original FP32 weights or byte-identical PyTorch ZIP archives.

```python
from pointer_copy_gate import PointerCopyGate
copy = PointerCopyGate(d_model=768)
# full sequence, logits predict x[t+1]
logp = copy(lm_logits, hidden, causal_attention, byte_ids, enabled=True)
# one decode step, all supplied keys aligned to byte_ids
logp_t = copy(last_logits, last_hidden, last_attention, byte_ids,
              enabled=True, query_start=byte_ids.shape[1] - 1)
```

Parameter overhead = `D+1` (e.g. 769 / 122,100,000 = 0.000630%). The module owns zero cache tensors or buffers. **Zero added KV bytes does not mean zero extra memory or latency:** attention materialization, temporary FP32 tensors and retained byte IDs may cost memory. If Fast-KV cannot expose existing attention and existing byte history without changing cache semantics, fail integration; do not claim end-to-end zero overhead. CUDA scatter-add may be nondeterministic; require deterministic kernels and exact GPU prefix checks before integration. The FP32 simplex tolerance is 1e-6, not mathematical bit-exact sum for arbitrary floating values. Upstream logits, hidden states, and attention must themselves be causal. No tokenizer or dependency beyond PyTorch at runtime; pytest is test-only.

## Observed standalone DEV test results (2026-12-07)

Python CPU environment, PyTorch 2.10.0+cpu, pytest 9.0.2, no CUDA. First run: **17 passed, 4 failed** (2.88 s). All 16 mechanical checks passed; seed 4 passed the synthetic gate. The other four seeds stopped early on hex where the baseline was already perfect. Diagnostic run changed reporting only to collect every domain before asserting the same threshold; **17 passed, 4 failed** (3.06 s). These are not independent scientific replications. No threshold, optimizer, training data or architecture was tuned after seeing the result.

Toy design: 5 seeds (0–4); per seed and domain 24 unique training strings, 16 disjoint test strings; 4 epochs, 16 Adam updates, lr 0.03; matched 12-dimensional fixed random embeddings, identical LM initialization, training examples, optimizer settings and aligned source context. Both arms receive the same known positional alignment, not learned attention. Standard LM uses its ordinary linear byte readout; candidate adds the trainable copy gate. Greedy rollout appends actual predictions to its prefix, fixed output length, no teacher-forced evaluation. Prompt is source + `|`. This is a deliberately simplified oracle-aligned mechanism probe, not a trained full transformer, not a test of autonomous pointer selection, and not a compute-matched claim about real models. Exact strings are held out, not all overlapping byte windows; no corpus leakage certification is implied. Synthetic numeric strings are identifiers, not mathematical reasoning training. No generalist corpus was used.

Original toy gate (specified in test before execution): every domain in every seed must achieve >=90% exact-copy and >=20 percentage-point improvement over LM. Ceiling effects can make that criterion impossible, and the threshold is preserved rather than silently relaxed. The diagnostic numbers are exact counts out of 16 per seed/domain (LM / pointer):

| Seed | Hex | UUID | camelCase | Numbers |
|---|---:|---:|---:|---:|
| 0 | 16/16 | 0/0 | 0/8 | 16/16 |
| 1 | 16/16 | 0/16 | 0/4 | 16/16 |
| 2 | 16/16 | 16/16 | 0/10 | 16/16 |
| 3 | 16/16 | 0/16 | 0/1 | 16/16 |
| 4 | 7/16 | 0/16 | 0/15 | 2/16 |
| Total (out of 80 per arm/domain) | 71/80 | 16/64 | 0/38 | 66/80 |

Overall: LM 153/320 (47.8125%); pointer 262/320 (81.875%); +34.0625 percentage points. UUID seed 0 tied at zero exact matches despite 88.9% byte accuracy. camelCase remained 47.5% exact. The perfect baseline on some domains and failure to reliably copy others falsify the specified toy gate. Preserve this negative rather than tune on these consumed test strings. The correct next diagnostic is gate saturation / source alignment / non-copy selectivity on new development data, not reusing these seeds for promotion.

Run from repository root:

```sh
python -m pytest -q prototypes/phase99_pointer_copy_gate
python -m pytest -q prototypes/phase99_pointer_copy_gate -k 'not synthetic_verbatim_copy'
python -m pytest -q -s prototypes/phase99_pointer_copy_gate -k synthetic_verbatim_copy
```

The first and third commands intentionally fail the unchanged synthetic gate on the observed environment; the second isolates mechanical checks. A failure is not a packaging defect or permission to discard a negative outcome.

## Proposed real-model falsification contract — not executed or authorized

Repository `spoonman136668-ai/NexusExpanse`, inspected main SHA `6add32128306c4bfed0f84473e002e57605a5d7b`, tree `24f996959a4ca092b942113bae9116fdc3ada3ff`; `AGENTS.md` at that commit imposes five-pillar and anti-drift controls. Main runtime snapshot, actual layer topology, d_model, Fast-KV interface, runner identity, corpus and anchor hashes still require verification. The prompt describes 122.1M / 4+12 layers; the repository contract describes a different historical baseline and modular boundary. Do not infer actual topology from the prototype. No branch creation, full repository regression, GPU first-use, merge, or deployment performed.

Before any scored model compute, lock exact checkpoint, source/tree, train/eval/anchor and benchmark hashes, dataset byte counts, GPU/toolchain, budgets, seeds, decoding policy, exclusion/leakage receipts, and independent acceptance owner. Freeze the following proposed protocol in the repository with explicit owner authorization; it is not an executed or accepted preregistration. Use fresh disjoint seeds (proposed 9901–9905) and unseen strings; never reuse the toy test data for science.

- Arm A: standard LM continuation from same verified warm start. Arm B: same LM plus pointer gate and existing causal attention. Strong controls: matched parameter-count LM-only readout, shuffled causal attention copy ablation, fixed gate ablation, gate-off control. Match training raw bytes, order, optimizer, updates, information access, decode length, seeds and compute budget; report actual wall-clock, peak VRAM and FLOPs. No donor execution. Train on generalist material with actual UTF-8 math share <=15% of total training bytes, verified before dispatch.
- Evaluate exact-match and byte accuracy independently on held-out hex, UUID, camelCase, decimal identifiers, UTF-8 multibyte text, repeated bytes, distractor spans, long-distance copying, unseen layouts and no-copy tasks; include altered prompts and shuffled-attention controls. Use equal-length greedy completions and report per-domain counts and confidence intervals. Proposed primary gate: >=90% exact copy overall and >=10 percentage-point mean gain over strongest matched control on a locked challenging copy subset with sufficient headroom, positive paired gain in all five seeds, no per-domain exact-match regression on full evaluation; if control is at ceiling on primary subset, no superiority claim. No-copy tasks must show no degradation. These are proposed future thresholds, not a retroactive reinterpretation of the toy result.
- Retention: `fw128` BPB delta <=+0.01 relative to warm start in every seed. Evaluate `fw192`, held-out prose/science and multi-language code BPB, non-math instruction/reasoning, bounded math, epistemic calibration/abstention/Harbor-Bridge independently. Reject regressions under repository five-pillar policy, even if aggregate BPB improves. Exclude exact shared 32-byte windows between training/eval/anchor streams and excluded benchmark packs. Report exact counts and corpus hashes.
- Engineering: mandatory full final repository pytest suite and builds on exact candidate SHA/platform; `benchmarks/prefix_causality_dev.py` 100 probes, max logit discrepancy exactly 0.0; parallel-v-stream log-prob max abs difference <=1e-5; flag-off bit-identical outputs, canonical INT8 export/restore/repack plus verify/generate/Fast-KV/specialist routing parity; <=0.1% extra parameters, exactly 0 extra KV bytes in allocator/caller accounting, `donor_forward_calls == 0`. Profile memory and throughput on actual RTX 5070 Ti; record temporary attention storage. Any invariant failure blocks acceptance. Separate independent reproduction and owner-approved deployment from engineering CI.

**Verdicts:** standalone mechanics PASS; synthetic superiority FAIL; full engineering UNVERIFIED; scientific promotion UNVERIFIED / blocked by toy gate; deployment NOT PERFORMED. No paid services, no external model calls, no automatic memory admission. No requirement to run GPU qualification to inspect this ZIP.
