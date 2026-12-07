# Phase 100 — Zero-Weight Raw-Byte Grammar Masking

## Scope and provenance

Standalone development prototype for `spoonman136668-ai/NexusExpanse`.
Repository read-only inspection on 2026-12-07: `main` =
`6add32128306c4bfed0f84473e002e57605a5d7b`, tree
`24f996959a4ca092b942113bae9116fdc3ada3ff`. `dev/prototypes` was not
resolved; repository reports push permission for the owner connection.
Root `AGENTS.md` requires pre-phase baseline, custody, regression, local
hardware and scientific controls. No source checkout or live runner execution
was performed. This archive is not a repository candidate commit or acceptance
receipt. No source refs, model weights, checkpoints or Git branches changed.

## API and integration contract

Runtime requires only Python standard library and PyTorch. Pytest is a test-only
dependency. Start a fresh state for the generated response (not arbitrary prompt
bytes); one state per sequence or beam. Grammar state is independent of model
state; memory is O(max_depth) plus a bounded CPU mask cache (256 entries, up to
65,536 mask payload bytes, excluding Python/tensor metadata). This is additional
host-side state, not KV cache. It adds zero learned parameters. No donor is loaded
or called. `mask()` returns a fresh `torch.bool[256]`; caller mutation cannot alter
the cache. `mask_logits` accepts one floating 256-element tensor and preserves
its dtype and device. Flag off returns the original tensor object unchanged.

```python
from byte_grammar_mask import ByteGrammarMask, mask_logits

grammar = ByteGrammarMask('json', max_depth=32)
output = bytearray()
# next_logits is supplied by the existing autoregressive model.
# The existing sampler must consume masked logits, not the original logits.
for _ in range(sample_budget):
    logits = next_logits()
    legal_logits = mask_logits(logits, grammar)
    byte_id = int(legal_logits.argmax().item())  # or existing legal-only sampler
    grammar.step(byte_id)
    output.append(byte_id)
    # Feed byte_id to the existing autoregressive model before the next call.
    # External termination is allowed only if grammar.complete is true.
# Reserve max_depth + 32 extra bytes, or fail closed if the total cap is exceeded.
output.extend(grammar.finish())
assert grammar.complete
result = bytes(output).decode('utf-8', errors='strict')
```

If generation continues after `finish()`, every forced suffix byte must also be
fed through the existing model/cache in order. The wrapper must not call the
model to predict a future byte before preceding bytes are fed. Never insert an
EOS sentinel into the byte vocabulary. A completed numeric root is still
extendable; `complete` means safe to stop, not mandatory stopping. Do not call
`finish` mid-stream or advertise an unfinished response as valid. The sample
budget is distinct from the total output budget; reserve the suffix capacity
inside the latter. The forced suffix is deterministic, not model-sampled, and
may change intended content. Track its frequency and length. No grammar logic
should run when the feature flag is off. These are proposed integration rules;
no NexusExpanse runtime call sites have been modified or qualified.

### Mode boundaries

* `json`: RFC 8259 syntactic grammar with an explicit depth cap; object keys must
  be strings, no trailing commas, strict number grammar, literals, legal escapes,
  and legal Unicode scalar-value UTF-8. JSON escaped surrogate code units are
  permitted by RFC 8259 ABNF; this does not guarantee interoperable Unicode
  scalars after escape decoding. Duplicate keys and arbitrary JSON number ranges
  are syntactically legal, not schema guarantees. Host `json.loads` may impose
  separate integer digit/resource limits for very long outputs. BOM rejected.
* `code`: lexical matching of parentheses, brackets, braces, single/double/triple
  quotes and backslash escapes within quoted strings. It is not a Python or
  multi-language parser; it does not support language-specific comment, raw
  string, interpolation or indentation semantics. Balanced output is not
  necessarily executable, safe or meaningful code. ASCII controls outside
  strings are permitted by this lexical subset.
* `answer`: exact `<answer>` opening and first exact `</answer>` closing.
* `fence`: exact bare opening fence (` ``` ` followed by LF) and first LF +
  three-backtick closing fence. No language label support. Wrapper body is UTF-8
  text, not recursively grammar-checked code or JSON. Trailing RFC JSON whitespace
  is allowed after wrapper closure. The first matching closing sentinel wins.

No all-byte relaxation is permitted. Nonfinite incoming logits are unavailable;
if no legal finite score survives, choose among legal bytes using uniform legal
logits. Invalid byte transitions or invalid tensor shape/dtype raise errors.
All tests assume a new instance and supported mode; invalid externally modified
internal state is not supported.

## Executed engineering evidence (synthetic CPU only)

Python/PyTorch CPU runtime, torch 2.10.0+cpu, pytest 9.0.2. Run:

```powershell
Set-Location prototypes/phase100_byte_grammar_mask
python -m pytest -q -s
```

Final standalone run: 75 passed in 4.77 s. 128 streams per mode, 48 sampled
steps each, including random scores, illegal-byte preference, all-NaN and
all-infinite/negative-infinite logits; 512/512 completed outputs satisfy their
mode's independent oracle and strict UTF-8. Zero all-masked deadlocks at 24,576
sampled steps. 100 independent grammar-prefix probes show exact equality of
masks and masked logits for identical prefixes. Flag-off tests preserve tensor
identity and bit patterns (including NaN and signed zero) across float32,
bfloat16 and float16. Model-level prefix causality and serialization not tested.

| Synthetic matched scores, 128 per arm | Unconstrained | Masked + finish |
|---|---:|---:|
| JSON parses with `json.loads` | 0/128 | 128/128 |
| Code UTF-8 and lexical balance | 0/128 | 128/128 |

These are deliberately weak random-score controls; they verify the enforcement
mechanism, NOT language-model gains. Masked arm includes explicit suffix repair;
its total output length can be greater than the baseline. No semantic or
throughput conclusion may be drawn from this comparison.

| CPU median, 5 warmed samples | ms/byte | <0.1 ms |
|---|---:|---|
| JSON | 0.024846 | PASS |
| Code | 0.025712 | PASS |
| Answer | 0.022468 | PASS |
| Fence | 0.022856 | PASS |

Timing includes mask, apply and state transition, excludes model forward,
sampling, device synchronization, and finish. It is not target GPU throughput.
First development run: 68 passed, 1 failed (unhashable mutable set at code depth
limit); fixed by keeping the delimiter set immutable. Expanded suite rerun
passed. No scientific trial was consumed or tuned.

## Falsification protocol — proposed, not executed or qualified

Hypothesis: at identical checkpoint, information, prompts and decoding budget,
constrained decoding improves format validity without unacceptable semantic
accuracy or throughput loss. Syntax is not intelligence. Freeze corpus and
snapshot hashes, code/tree hashes, prompts, grader/version, split, sampler,
seeds, thresholds and hardware before any model-scored compute. Five fixed
seeds: 100, 101, 102, 103, 104; use held-out JSON/code/structured-answer prompts
and the existing eval-ladder format subsets. No training or weight changes.
Use official existing evaluation data and keep holdouts sealed; apply the repo
zero shared 32-byte window leakage check to any development/training sources.
Do not add a math-focused corpus; if any corpus is used for generalist
qualification, verify <=15% math share by raw UTF-8 bytes.

Arms: A = unchanged baseline; B = grammar mask + budget-aware completion;
C = baseline + deterministic post-hoc structural repair (if feasible, freeze
repair code before scoring); D = grammar mask without completion repair,
report incomplete outputs as invalid. A and B use identical total output
byte caps, prompts, seeds and sampling settings; reserve suffix bytes within
B's cap and report actual lengths, forced suffix count and sampling steps.
For equal-length throughput probes use fixed length, identical prefix, sampler
and cache settings and separately measure completion overhead. Preserve all
failed cases; no post-result threshold edits. Use paired item/seed differences
and paired bootstrap intervals across prompt items (resample prompts, not
individual bytes); report per-pillar and per-mode strata separately. Grade
semantics independently of syntax; invalid outputs count as incorrect rather
than being excluded. Test wrong-but-valid JSON, empty wrappers, and balanced
but non-compiling code as negative controls. Include UTF-8 boundary, deep
nesting, long numeric roots and hostile logit cases. For real code validity use
language-specific parsing/compilation/unit checks in an authorized environment;
lexical balance alone cannot pass an executable-code claim.

Proposed thresholds, requiring owner confirmation/freeze before scored runs:

| Gate | Threshold |
|---|---|
| JSON syntax + UTF-8 | 100% valid completed outputs, truncation counts as failure |
| Code lexical balance + UTF-8 | 100% valid completed outputs |
| Code parser/compile/unit correctness | No regression relative to A; report separately |
| Wrapper format | 100% on matching wrapper tasks |
| eval-ladder format pass rate | At least +5 percentage points vs A unless A already >=95%; then B >= A |
| Semantic accuracy | B-A >= -1 percentage point in each pillar; lower paired 95% CI >= -1 pp (otherwise inconclusive/fail) |
| Throughput | B/A >= 0.95 on target RTX 5070 Ti, median across paired seeds; disclose p95 per-step overhead |
| Standalone mask latency | <0.1 ms/byte, including target device transfer and synchronized masking |
| Prefix causality | Exact 0.0 max discrepancy across native 100 probes plus grammar probes |
| Flag-off, INT8 replay | Bit-exact against pinned baseline; existing snapshot/verify/generate/Fast-KV/specialist tests |
| Model parameter/weight/KV change | 0 added params, exact weight hashes, 0 KV bytes |
| Donor calls | 0 |
| fw128 drift | <= +0.01 BPB; no code/prose/non-math regression; report fw192 |
| Existing offline regression | All required baseline tests pass, full final candidate SHA/platform custody |

Run all existing five-pillar and Harbor-Bridge/epistemic memory/abstention/tool
firewall suites as required by `AGENTS.md`. Independent acceptance must include
full regression on the exact candidate, native prefix-causality and INT8 replay,
RTX 5070 Ti end-to-end measurements with CUDA synchronization and warmed runs,
and sealed evaluation. Verify the GPU actually used and model snapshot/runner
identity, not just a reported speed. Do not dispatch any runner or first-use
scientific evaluation without the applicable authority. If format improves but
semantics, safety, throughput or baseline controls fail, reject or leave DEV-only.
No promotion, training, deployment or release is authorized by this document.

## Verdict and outstanding controls

* ENGINEERING: PASS for standalone CPU tests only. Native full regression,
  exact integration candidate, runner/CI custody and GPU target not verified.
* SCIENTIFIC: UNVERIFIED. No actual model outputs, eval-ladder scores or semantic
  comparison yet; no claim of improved intelligence or model accuracy.
* DEPLOYMENT: NOT PERFORMED. The branch is not created here because the
  repository's pre-phase qualification/custody controls have not been satisfied.
  Deliverable is an isolated ZIP, not a release or commit.
