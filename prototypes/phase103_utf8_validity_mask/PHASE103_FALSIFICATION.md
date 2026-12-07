# Phase 103 — Zero-Weight UTF-8 Validity Mask

Status: standalone CPU prototype; not integrated, not deployed, not scientifically qualified.

## Architecture and contract

RFC 3629 (https://www.rfc-editor.org/rfc/rfc3629) defines the UTF-8 scalar encoding grammar. Eight reachable DFA states represent a character boundary, one/two/three pending continuation bytes, and the special E0/ED/F0/F4 lead-byte restrictions. Reject is represented by -1, not a reachable generation state. The immutable CPU transition map drives one state per stream. Per device and control policy, two cached 11 x 256 boolean tensors hold legal and illegal rows (2,816 bytes each, 5,632 bytes combined, excluding tensor metadata); three extra rows reserve space for complete characters at a fixed byte horizon. This is not KV cache or a model parameter. Temporary logits/repair tensors and Python state also occupy ordinary runtime memory. No tokenizer, model, teacher, optimizer, training, or external service is used.

The control policy excludes ASCII C0 and DEL except TAB/LF/CR. It does not exclude Unicode C1 controls, format characters or noncharacters; these are valid RFC 3629 scalar encodings. Printable ASCII, code, CJK and emoji remain legal. Do not enable this policy on corpora containing prohibited controls when claiming BPB nonincrease. A valid encoding does not imply readable, safe, factually correct, or syntactically correct text.

### Decoder interface example (not a Nexus runtime patch)

```python
import torch
from utf8_validity_mask import UTF8ValidityMask

# Expose these options in an eventual host CLI: --utf8-validity-mask and
# --disallow-control-bytes (opt-in; no runtime/CLI changes in this prototype).
mask = UTF8ValidityMask(enabled=True, disallow_control_bytes=False,
                        device='cpu')  # match model logits device
output = bytearray()
max_new_bytes = 256
# logits_for_prefix is the existing host decoder callback, not a donor.
# It must supply a 256-element floating-point tensor for the next byte.
for i in range(max_new_bytes):
    remaining = max_new_bytes - i
    logits = logits_for_prefix(bytes(output))
    legal_logits = mask.mask_logits(logits, remaining)
    temperature = 0.7
    if temperature == 0:
        byte = int(legal_logits.argmax())
    else:
        scores = legal_logits.float()
        byte = int(torch.multinomial(torch.softmax(
            (scores - scores.max()) / temperature, dim=-1), 1))
    mask.advance(byte, remaining)
    output.append(byte)
    # A stop request may be honored only when mask.can_stop() is true.
mask.finish()
text = bytes(output).decode('utf-8', errors='strict')
```

The example assumes a complete valid prompt and that output begins at a character boundary. For a raw prompt split inside a code point, consume its valid prefix and decode the concatenated stream, not the continuation fragment alone; reject an invalid prompt or start a separate output stream. In streaming, buffer bytes until a complete scalar is available for publication. An external cancellation must discard an unpublished partial scalar or complete it within the reserved budget. Never use replacement decoding to claim UTF-8 validity. At exhausted or inconsistent budgets, raise rather than unmask illegal bytes. No mask call is needed at zero remaining bytes. Never toggle the feature mid-sequence without resetting/reconstructing state. Each beam/sequence needs its own state. Apply before sampling/top-k/top-p, preserve -inf on illegal bytes, and use numerically stable centered temperature scaling. The fast path (`repair_nonfinite=False`) requires at least one finite legal logit and no NaN/+inf in legal logits. Default repair maps NaN to -inf, +inf to the dtype maximum and restores a uniform legal distribution if all legal logits are unusable; it never relaxes UTF-8 legality. If composing with Phase 100 or other hard constraints, intersect legal sets first and use only that intersection for fallback; an empty intersection must fail closed rather than violate either grammar. Integration/composition is not implemented here.

### Why it works

Induction: start at ACCEPT; each allowed byte either encodes an ASCII scalar or moves along a valid RFC 3629 multibyte prefix. Special lead states reject overlongs, surrogates and values beyond U+10FFFF. At a known generation horizon a lead is legal only if all required continuation bytes fit; every pending state has at least one legal continuation. Finish at ACCEPT, therefore the entire emitted sequence is a concatenation of legal scalar encodings. Strict prefix causality holds for identical prior bytes, supplied logits and externally fixed remaining budget. Do not derive a generation budget from unseen target text in a causal scoring experiment.

## Standalone execution

```powershell
cd prototypes/phase103_utf8_validity_mask
python -m pytest -q -s test_utf8_validity_mask.py
```

Runtime dependencies: Python stdlib and PyTorch; test dependency: pytest. No install command or network requirement. Tested Python 3.13.5 / PyTorch 2.10.0+cpu / pytest 9.0.2, Linux x86_64. CPU thread environment OMP_NUM_THREADS=1 MKL_NUM_THREADS=1. Final result: **45 passed, 1 skipped in 3.28 s**. CUDA equivalence skipped because CUDA was unavailable. 640 synthetic streams (80 each for 4 temperatures x 2 control policies) strictly decoded, 0 invalid. Independent oracle enumerates all 1,112,064 Unicode scalar values, checks all 256 possible next bytes in all eight representative states under both control policies. 100 matched prefix probes had zero discrepancy. Bitwise flag-off identity includes NaN, infinities and signed zero in FP32/BF16. Median CPU mask + advance, five repeats of 4,000 bytes: fast 0.003629 ms/byte; default repaired 0.017968 ms/byte. Both pass 0.05 ms; default does not meet aspirational 0.01 ms. These are synthetic CPU measurements, not end-to-end generation or GPU timings.

Initial run: 41 passed, 2 failed, 1 skipped. The independent incremental-decoder test was flawed: Python could defer rejecting ED A0 until receiving another byte. Replaced the oracle with independent enumeration of complete strict Unicode scalar encodings, not a relaxed DFA. Subsequent run: 43 passed, 1 skipped. Added 100 prefix probes and stable-temperature repair check; final result above. No scored model experiment was consumed.

## Proposed frozen model falsification protocol (NOT RUN)

Before any scored model execution, bind exact candidate SHA/tree, base snapshot SHA-256, immutable corpus and prompt manifests, five seeds (103,104,105,106,107), byte counts and fixed budgets, runner identity, environment, and sampling configuration. Freeze arm definitions and receipts in the existing repo workflow; do not substitute this document for required owner qualification. Keep model and sampling settings identical except masking; no training, donor calls, changed weights, KV cache changes, or extra model passes. Use identical prompts, known output horizons, seeds, samplers and byte budgets, and randomized paired arm order. Evaluate temperatures 0.0, 0.7, 1.0, 1.2 separately, not as an aggregate. Arm A: flag-off; arm B: default protected RFC-only mask; arm C: optional C0/DEL policy reported separately. Fast path is a separate engineering optimization, not a replacement for B without finite-logit evidence. Use strict UTF-8 decoding and count incomplete tail characters as invalid; record per-arm/per-temperature invalid stream count, invalid byte offsets, number of generated bytes, and exact numerator/denominator. Empty output cannot count as a successful generation; check byte budgets and finish behavior. Use at least 500 streams per temperature per arm across five seeds, stratified across all five pillars. Include adversarial logits and boundary-cut cases as engineering tests, not model data. No synthetic-invalid-rate baseline claim from CPU tests.

| Gate | Preregistered threshold | Status |
|---|---|---|
| Invalid UTF-8 streams | B = 0.0% at every temperature/seed; report A even if already zero | Synthetic B pass; real model unverified |
| Held-out valid-text BPB | B minus A <= 0.0, each domain and aggregate, at teacher-forced T=1; report per-temp conditional NLL separately (greedy T=0 has no probabilistic BPB) | Synthetic conditional nonincrease only |
| Decode throughput | Paired B/A >= 0.98 at every temperature on target GPU, including masking, sampling, state update and output handling | Unverified |
| Mask latency | CPU/GPU measured with appropriate synchronization < 0.05 ms/byte, design target < 0.01 ms | CPU pass; protected design target miss; GPU unverified |
| Prefix causality | 0.0 discrepancy in existing 100-probe integration harness, fixed known horizon | Standalone pass only |
| Flag-off/INT8 | Exact baseline output and byte/bit serialization parity | Standalone logit identity pass; model unverified |
| Weight/parameter/KV/donor | 0 modifications, 0 model parameters, 0 KV bytes, 0 donor calls | Structural prototype only; integrated counters unverified |
| Generalist anti-drift | Five-pillar independent scores, no code/prose/instruction regression; fw128 <= +0.01; existing safety regression suites pass | Unverified |

BPB: for a valid target byte y, finite logits, and legal set L containing y, P_mask(y)=P_base(y)/P_base(L), so delta NLL in bits = log2(P_base(L)) <= 0. This is constrained-distribution renormalization, **not learned language improvement**. Use no target-length lookahead for teacher-forced scoring, report unchanged base BPB separately, and use only valid held-out data with the control policy off. Any prohibited target, malformed logit repair or zero-support ground truth must be separately counted and cannot be silently excluded to obtain a passing BPB. Use stable float64 accumulators and report raw deltas; do not tune tolerance after results. Greedy T=0 has a throughput/validity gate, not a meaningful sampled probability BPB. No training means the math byte cap does not apply to training here; verify any future corpus qualification satisfies repository policy, five pillars, leakage exclusions and held-out provenance.

Throughput: warm up each arm, then measure synchronized end-to-end wall time with identical requested byte counts, batch size, prompt lengths, cache configuration and dtype; record throughput and p50/p95 step latency, peak VRAM, actual generated bytes, invalidity, and failure counts. Use five matched seeds, report every pair and per-temperature median ratio; require every temperature median >= 0.98. No truncating slow/invalid trials. Also verify no new KV allocations and exact base checkpoint hashes. Full final offline repository regression, existing prefix/INT8/five-pillar suites and owner-approved acceptance on actual candidate SHA/platforms required before integration/promotion. Stop and preserve receipts on any failed threshold; do not promote or retune on held-out results.

## Custody and delivery

Repo: spoonman136668-ai/NexusExpanse. Observed main SHA 6add32128306c4bfed0f84473e002e57605a5d7b, tree 24f996959a4ca092b942113bae9116fdc3ada3ff. GitHub connector reported push permission; dev/prototypes lookup returned no ref. AGENTS.md at pinned main requires pre-phase branch baseline/provenance checks, which were not completed; target GPU unavailable and full repo regression not run. ZIP fallback avoids creating or modifying refs under incomplete qualification. No GitHub changes, PR, CI dispatch, model run or deployment performed. No new durable memory admission.

ENGINEERING: standalone CPU PASS, target-device and integrated qualification UNVERIFIED.
SCIENTIFIC: UNVERIFIED; structural encoding validity and synthetic tests are not evidence of learned capability.
DEPLOYMENT: NOT PERFORMED.
