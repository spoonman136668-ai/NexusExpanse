# Phase 164 — Format-aligned high-signal raw-byte SFT pack

**Scope:** standalone CPU-only corpus builder for `spoonman136668-ai/NexusExpanse`.
No change to model parameters, snapshots, training harness, `main`, release tags,
`nexus/`, or `nexus_expanse/`. No network or GPU use by this package. No donor
calls. Python 3.10+; all builder and test imports are standard library. Pytest is
an optional runner; the exact same tests can be run with unittest.

## 1. Source custody and compatibility

Read-only inspected repository references (2026-12-07):

| Ref | Commit | Tree |
|---|---|---|
| `dev/prototypes` | `3815e3ad37a5d543023d613de1a7cab5a9a15776` | `ace814a3455527aef5abcd38d737aab669e7de16` |
| `dev/v3.16-phase71-narrow-byte-stem` | `f2be574d721b4e677d3d2fe2eeaa585c3e0ef032` | `53fd3de56a1a3ec968eeaa9b1a1210b7f8f5c0dc` |
| `dev/v3.16-phase78b-dola-surgery-speed-polish` | `f7b36ff6477617cfcc55d7f78de40ad18ebf6eca` | `d1193445ed2e29ddda62074767e02b903de90b13` |
| `main` (read only) | `6add32128306c4bfed0f84473e002e57605a5d7b` | `24f996959a4ca092b942113bae9116fdc3ada3ff` |

Native checked-in source, pinned to Phase 71:

- [AGENTS.md](https://github.com/spoonman136668-ai/NexusExpanse/blob/f2be574d721b4e677d3d2fe2eeaa585c3e0ef032/AGENTS.md): raw bytes, math/formal content cap, holdout firewall, independent pillar qualification.
- [scripts/prepare_reasoning_curriculum.py:23–111](https://github.com/spoonman136668-ai/NexusExpanse/blob/f2be574d721b4e677d3d2fe2eeaa585c3e0ef032/scripts/prepare_reasoning_curriculum.py#L23-L111), Git blob `299e9ddf365bc0bc13be5c0ec4b6ace5f471eed8`: literal `prompt + answer + b"\n\n"`, optional `<think>steps</think>\nanswer`.
- [benchmarks/gate17_gpu_scaling_harness.py:148–190](https://github.com/spoonman136668-ai/NexusExpanse/blob/f2be574d721b4e677d3d2fe2eeaa585c3e0ef032/benchmarks/gate17_gpu_scaling_harness.py#L148-L190), Git blob `7c458dfc6c02327d32cd901470fdaf5cdfe1f852`: `load_corpora(args)` accepts distinct raw train/eval files and reports SHA-256; no tokenizer or chat-template parser. Lines 328–364 establish contiguous next-byte windows and batch geometry.
- [nexus_expanse/corpus_firewall.py](https://github.com/spoonman136668-ai/NexusExpanse/blob/f2be574d721b4e677d3d2fe2eeaa585c3e0ef032/nexus_expanse/corpus_firewall.py): also checks decoded JSONL content and hex fields, not only escaped on-disk text.

The test suite executes verbatim checked-in `scratchpad` and `load_corpora`
functions copied from those inspected files, with the native single-stream
branch and actual temporary byte files. No PyTorch is needed for that branch.
This is a **source-excerpt compatibility test**, not execution of the entire
training module. For stronger local source custody set `NEXUS_PHASE71_ROOT` to
a checkout of the pinned SHA; the same test then verifies both Git blob IDs and
AST equality of the copied functions against the checkout. This optional
checkout comparison was not run in the delivered environment.

**Important blocker:** no separate live `e4`/`e5` SFT-specific script was found in
the inspected trees or SFT branch search. Actual live loss masking, prompt
convention, record boundaries and effective batch/context/accumulation remain
unverified. Do not assume the native raw-stream trainer is identical to that
live SFT trainer. Do not train until its input and loss-mask contract is checked.

## 2. Input schema and source adapters

Each local JSONL (including externally exported Parquet-as-JSONL) line must be
an object with domain, exact prompt, and exact completion. Example lines:

```jsonl
{"domain":"code","prompt":"# Return the sum of two values.\ndef add(a,b):\n    ","completion":"return a+b\n","language":"python","code_mode":"continuation","tests":[{"args":[3,4],"expected":7}]}
{"domain":"instruction","prompt":"Explain why a backup needs a checksum.\n","completion":"A checksum allows comparison of the restored bytes against the original digest.\n"}
{"domain":"logic_reasoning","prompt":"A precedes B, and B precedes C. Which is earliest?\n","reasoning":"The ordering is transitive, so A precedes both other items.","completion":"A\n"}
{"domain":"math","prompt":"17+6=","reasoning":"Add 3 to reach 20, then add the remaining 3.","completion":"23\n"}
```

- `prompt` aliases: `instruction`, `task_prompt`; completion aliases:
  `response`, `output`, `answer`, `continuation`; reasoning alias `steps`.
  Conflicting aliases reject. These are input adapter fields, not chat tokens.
- The prompt must already include the exact task-specific separator or
  indentation where appropriate. No separator is silently injected between
  prompt and completion. LF record delimiter is appended verbatim, even if the
  answer already ends in LF (native curriculum behavior). Do not supply
  pre-appended record delimiters. No newline normalization or Unicode
  normalization; exact source UTF-8 bytes are preserved after JSON decoding.
- Python default `code_mode=completion` parses complete source in completion.
  For native code continuations use `code_mode=continuation` and a syntactically
  valid combined prompt+completion. Markdown code fences are not stripped.
  Set `language` explicitly for non-Python code; such content is not syntax- or
  unit-verified by this prototype. Use curated, independently tested sources.
- Logic and math require nonempty useful steps and a single-line final answer.
  Preframed `<think>...</think>\nanswer` is accepted instead of a separate
  reasoning field; the two must not coexist. This checks form, not correctness.
- Text adapter: `--text instruction=some.txt`; one prompt/completion per file,
  separated by the adapter-only `\n---ANSWER---\n` (customizable with
  `--text-separator`). Ensure the prompt itself has the desired native boundary.
  For math/logic plain text use the preframed form. Text adapter does not infer
  prompt boundaries, domains, or language.
- `Adapter` protocol: `records() -> Iterator[Input]`, `provenance() -> dict`.
  Custom adapters must be deterministic, return JSON-compatible stable
  provenance, and use stable local sources. `FixtureAdapter` is synthetic CPU
  qualification data, marked in the receipt; do not train on it. Fixture and
  real-source mixing is rejected.
- Malformed UTF-8/JSON, conflicting aliases, oversized lines, invalid schema,
  empty answers, and placeholders are counted and rejected. Blank JSONL lines
  are ignored; no attempt is made to repair corrupted content. Input line cap
  2 MiB; rendered record cap 256 KiB. Missing/unreadable source files abort.

## 3. Hard gates and quality filters

**Firewall:** index every literal sliding 32-byte window of every supplied eval
file, including byte offsets inside multibyte characters and chunk boundaries.
For `.jsonl`, `.ndjson` and `.json`, also index decoded strings, canonical
structured representations, prompt/continuation adjacency, and supported hex
fields. Missing, duplicate resolved paths, malformed structured eval files and
files shorter than 32 bytes fail closed. CLI defaults to exactly eight paths;
use `--expected-eval-files N` only for an explicitly defined alternative set.
Supply **all** held-out sets including fw128, fw192, ladder and other excluded
packs, with the count adjusted to the approved set. Names, raw byte counts,
SHA-256 and distinct window index size are recorded; files are rehashed before
publication. Candidate checks include the complete emitted record and the last
31 bytes of the already accepted stream; final output is reread and rescanned
across shard boundaries. No blocked text is printed. Exact zero applies to the
supplied bytes/decoded projections only; it is not proof against semantic,
paraphrased or unsupplied evaluation leakage. Overlap counts are first-reason
rejection counts for otherwise normalizable candidates; rejected malformed or
low-signal records are not exhaustively overlap-classified.

**Domain budget:** all framed bytes (prompt, completion, reasoning, LF
separator) count in their assigned domain. Enforce integer inequality
`100 * (math_bytes + logic_reasoning_bytes) <= 15 * total_bytes`.
This is deliberately stricter than a math-only cap to cover the repo's formal
verification restriction; it also caps verbal logic because the schema does
not distinguish formal from verbal logic. Nonmath records fill up to 85% of
maximum first; capped records are deferred, then accepted if the actual
integer budget permits; deferred nonmath can fill remaining capacity. Whole
records only, no truncation and no duplicated padding. Domain labels must be
curated upstream; the tool cannot prove mislabeled math absent. There is no
minimum quota per domain, and a tight budget or source order can starve one
of them. Inspect the actual domain mix before any training.

**Python quality:** `ast.parse` plus compile-for-syntax (never execute), rejects
empty/pass-only/docstring-only/ellipsis-only/NotImplementedError-only bodies.
Default `static_only` records with tests are counted as `not_executed`; a syntax
PASS is not correctness. `--verify-restricted` checks a deliberately small
subset of pure single-return integer/boolean functions, with JSON
`[{"args":[...],"expected":...}]` cases and/or top-level assertions. Child
process runs the builder's restricted AST interpreter, not submitted Python;
uses Python `-I -B`, temporary working directory, no shell, 2s timeout, bounded
AST nodes, expression fuel and integer size. Unsupported operations (imports,
attributes, calls within function, arbitrary loops, I/O, exponentiation, etc.)
are rejected, never executed. This is **not** a general OS sandbox and does not
claim to run arbitrary unit test suites. Arbitrary verification requires an
owner-qualified external OS-isolated verifier via the library callback; never
wire raw `exec`, `eval`, or `subprocess` of submitted source to that hook. Default
and restricted paths execute zero candidate Python. An arbitrary external hook
is outside the builder security guarantee. No test strings are emitted in
training bytes unless already intentionally part of prompt/completion.

**Anti-slop:** repeated character/substring suffix, low character entropy,
empty/stub strings, explicit truncation metadata, dangling fences and
non-code ellipsis endings rejected. Heuristic, not a guarantee against every
loop, truncation or incorrect answer. Code syntax does not establish logic;
reasoning form does not establish correct math or logic. Prioritize sources
with independent behavioral tests and checked worked answers, not generated
boilerplate. Exact dedup hashes the full framed record. Near dedup uses exact
64-byte completion shingles chosen via deterministic rolling-hash winnowing;
any shared selected shingle rejects the later record. A shared contiguous run
of >=127 bytes guarantees a common selected shingle; shorter near duplicates
can be missed, and shared valid boilerplate may be rejected. This is not
semantic dedup and is not a second exact-all-windows firewall. Memory scales
with distinct held-out windows and accepted dedup anchors; production-size
RAM, disk and throughput must be measured, not assumed.

## 4. One-command pack build (from prototype directory)

Use local, licensed, correctly labeled source exports; filenames below are
examples, not claims that these files exist in NexusExpanse. No datasets are
included or downloaded. Replace all eight eval paths with the protected files
actually used by the live training/evaluation pipeline.

```sh
python build_sft_pack.py --jsonl code.jsonl --jsonl instruction.jsonl --jsonl logic.jsonl --jsonl math.jsonl --eval held/fw128.bin --eval held/fw192.bin --eval held/code.bin --eval held/prose.bin --eval held/instruction.bin --eval held/math.bin --eval held/eval_ladder_pack.jsonl --eval held/livebench_official.jsonl --out ../phase164_pack --min-bytes 100000000 --max-bytes 150000000 --shard-bytes 8000000 --context 1024 --batch 8 --grad-accum 1
```

For a quick fixture-only smoke, use one locally created held-out file with at
least 32 bytes and `--fixture-count 40 --eval held.bin --expected-eval-files 1
--min-bytes 1 --max-bytes 8000 --out fixture_pack`. Never use that pack for
training or as evidence of real dataset scale.

Output is a new directory with `shard-00000.bin`, `shard-00001.bin`, ... and
`manifest.json`. Whole UTF-8 records remain within shards; byte concatenation
in **manifest order** reconstructs exactly the stream hashed in the receipt.
A minimum of 100,000,000 and maximum of 150,000,000 bytes (decimal MB) are CLI
defaults; insufficient valid source fails without publishing a pack. A
private staging directory is removed on ordinary failures, with a final
rename only after hashes, size, accounting, math cap and firewall readback
pass. Use a single writer and immutable source files; not designed as a
hostile concurrent filesystem transaction. Disk spool stores deferred records
as hex-encoded JSONL in temporary files; size can exceed output by multiples.
Ensure sufficient free disk/RAM. The manifest is deterministic: no wall-clock
fields, timestamps, or absolute source paths. One first rejection reason per
record; accepted + rejected = nonblank input records.

To assemble the single-stream file used by the checked-in loader, run this
from the pack directory (write the stream outside the pack; refuses existing
output and checks every shard and final stream digest):

```sh
python -c "import hashlib,json,pathlib; p=pathlib.Path('.'); m=json.loads((p/'manifest.json').read_bytes()); chunks=[(p/s['name']).read_bytes() for s in m['shards']]; assert all(len(c)==s['bytes'] and hashlib.sha256(c).hexdigest()==s['sha256'] for c,s in zip(chunks,m['shards'])); raw=b''.join(chunks); assert len(raw)==m['total_raw_bytes'] and hashlib.sha256(raw).hexdigest()==m['stream_sha256']; pathlib.Path('../stream-train.bin').open('xb').write(raw)"
```

The manifest reports a **planning estimate** for at most 1.5 nominal byte
passes: `floor(1.5 * (raw_bytes - 1) / (context * batch * grad_accum))` optimizer
steps. At 1024 context, batch 8, accumulation 1, nominal estimates are 18,310
steps for 100 MB and 27,465 for 150 MB. These geometry values are explicitly
assumed defaults, not the observed live Phase 71/122M SFT geometry. Confirm
actual context, effective batch and loss positions/sampling with the owner;
integer epoch schedules, padding, prompt masking and reshuffling can change
actual exposure. Do not round up or silently schedule 2 epochs. The builder
cannot enforce a separate trainer's byte exposure budget.

## 5. CPU qualification

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q test_build_sft_pack.py
python -m unittest -q test_build_sft_pack
```

For Windows PowerShell, set `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'` before
running `python -m pytest -q test_build_sft_pack.py`. No test imports pytest;
it is only the requested test runner. No network calls, model downloads, GPU,
or candidate Python execution are used. Tests cover exact/substring/multibyte
and cross-boundary firewall, all eight paths and malformed eval inputs,
integer 15% byte boundary and formal cap, malformed input continuation,
syntax/stubs, restricted verification and unsafe-expression rejection, mocked
timeout failure, duplicates, repeatability, cap/minimum, source mutation,
no overwrite, actual copied native format/loader, step estimate, and CLI.

Initial draft compile failed on one unmatched parenthesis (fixed). First full
pytest: 35 passed, one ellipsis-stub subtest failed (classified as truncation
instead of stub; fixed); 11.40 s. After correction: **35 test methods passed,
4 subtests passed, 0 failures, 11.01 s**. Delivery qualification is repeated
from the exact ZIP extraction; see accompanying response for final counts.

## 6. Status / next action

- **ENGINEERING:** standalone fixture-level gates pass; repo checked-in
  framing and raw-stream loader excerpt pass. Live SFT trainer contract remains
  unverified. A ZIP is not a repository commit, CI or accepted release.
- **SCIENTIFIC:** UNVERIFIED. Phase 163 counts are supplied context, not
  independently authenticated here. Real 100–150 MB pack (source license,
  semantic correctness, eight actual heldouts, throughput/RAM, domain balance)
  not run. No 122M model training, e5 BPB, pass@1 or learning gain measured.
- **DEPLOYMENT:** NOT PERFORMED; no branch/ref/tag changes, runner allocation,
  GPU dispatch, merge, release, paid API or external sandbox dispatch.

Before authorized GPU use: pin live `e5` base and live SFT script/loader; build
and audit real pack on CPU; verify source licenses and actual tests, all
holdout hashes and math/formal cap; freeze the dataset and matched control,
geometry, exact 1.5 epoch stop and preregistered eval seeds. Check fw128 anchor
`<= +0.01 BPB`, fw192, independent five-pillar held-outs, prefix causality,
INT8 parity and donor calls; do not promote if code/prose/instruction regress.
A corpus filter pass is not evidence that e5 solves more tasks.
