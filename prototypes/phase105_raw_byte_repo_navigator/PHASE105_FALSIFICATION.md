# Phase 105 — Surgical Raw-Byte Repo Navigator

Status: standalone DEV prototype; scientific protocol proposed, not executed.

## Engineering contract

`RawByteRepoNavigator(root)` creates an immutable, deterministic in-memory snapshot
of UTF-8 text. No model imports, parameters, weights, KV allocations, tokenizer,
vector database, donor calls, filesystem writes, or external runtime dependencies.
This does not mean injected retrieved context is free: actual model input bytes
still consume the existing context and KV budget. Index host RAM, index build time,
retrieval time, model prefill and decode costs must be measured separately.

```python
from raw_byte_repo_navigator import RawByteRepoNavigator
import json

nav = RawByteRepoNavigator('/path/to/stable/repository')
print(nav.snapshot_sha256)
files = json.loads(nav.list_files('*.py'))
while files['next_cursor'] is not None:
    files = json.loads(nav.list_files('*.py', cursor=files['next_cursor']))
defs = json.loads(nav.list_defs('pkg/core.py'))
raw = nav.read_symbol('pkg/core.py', 'Engine.run')
hits = json.loads(nav.grep_bytes(b'Engine'))
raw = nav.read_byte_span('pkg/core.py', 0, 32)
# Only trusted operator-supplied regex, never direct model-produced regex:
hits = json.loads(nav.grep_bytes(rb'class\s+Engine', regex=True, trusted_regex=True))
```

Successful return values are bytes, never Python objects requiring later unbounded
serialization. JSON metadata includes pagination/status or grep truncation; the
entire encoded return, including metadata, is capped at 2,048 bytes (or a lower
configured cap). Reads are exact half-open byte ranges; they can split UTF-8 code
points because no normalization or boundary adjustment is allowed. To inject a
standalone UTF-8 string, the caller must choose valid boundaries or carry partial
sequences into an adjacent chunk. Grep context is UTF-8 aligned; match coordinates
may fall inside a code point for byte regex/literal patterns. Match extents can
exceed the displayed context. Use further bounded span calls for full evidence.

Python AST names are parser-normalized identifiers, with qualified lexical names,
including nested functions/classes and decorators. AST ranges exclude the trailing
newline and comments beyond the AST node end; a decorated range includes the first
`@`. Syntax errors and Python BOMs are reported, not guessed. C/C++/JS/TS/Rust/Markdown
fallback reports single-line header extents only (`extent=header`), not complete
bodies, overload resolution, references or parser-grade symbol correctness. Regex
heuristics can miss multiline declarations and match commented text. Ambiguous
names and oversized reads fail explicitly. `fnmatchcase` glob semantics match `/`
as ordinary text; matching is case-sensitive. Grep is deterministic lexicographic
file order, non-overlapping match order, at most 10 hits; truncation is explicit.

## Threat model and operating envelope

* Trusted operator chooses a dedicated, stable, authorized repo snapshot; do not
  index credential-containing worktrees or allow a model to pick the root.
* POSIX only: descriptor-relative opens with `O_NOFOLLOW` at every component,
  inode/device checks, regular files only, no symlinks (including internal links),
  no hardlinks with link count above one, and no cross-device traversal. Path
  traversal, absolute/drive/UNC paths and excluded metadata directories are denied.
  Queries operate on snapshot bytes only, so later symlink substitution cannot
  redirect queries. The index deliberately fails closed on unsupported platforms,
  including native Windows. WSL/Linux on an appropriate stable filesystem is the
  intended initial qualification route; Windows reparse-point-safe handle walking
  must be separately implemented and tested before native Windows use.
* Concurrent directory renames/mount changes during ingestion, same-device bind
  mounts and hostile privileged filesystem writers are outside this prototype's
  threat model. Use a read-only isolated checkout/mount with no nested mounts for
  stronger deployment isolation. No claim of an OS sandbox. No automatic secret
  redaction: the caller must enforce an authorized corpus and data firewall.
* Defaults: 1 MiB per file, 16 MiB total UTF-8 payload, 20,000 scanned entries.
  Oversized/binary/non-UTF-8 files are omitted with a skipped count; exceeding the
  aggregate/entry limit aborts construction. Counts and snapshot SHA-256 are not a
  full Git-tree receipt; bind both Git tree and corpus manifest for experiments.
* `re` has no timeout. Only trusted operator regex is supported; untrusted/model
  regex must remain disabled. Literal grep is the default. No universal 50 ms
  guarantee for arbitrary repositories, patterns or hardware. The test measures
  warm per-operation p95 on a deterministic 207-file fixture, not cold indexing.
* Retrieval is data, not instruction. A future adapter must preserve provenance,
  reject instructions embedded in source, restrict access to the allowlisted
  snapshot, budget all returned/serialized bytes and sanitize fixed-size error
  responses. This prototype is not a tool execution controller.

## Five-seed falsification protocol (freeze before first scored use)

**Hypothesis:** surgical, query-directed evidence selection improves multi-file
coding QA and bug localization at the same total model context and compute budget.
No training, fine-tuning, weight update, donor, or checkpoint promotion is allowed.
All arms use the identical frozen NexusExpanse 122.1M checkpoint, decoding settings,
raw UTF-8 model interface, prompts, task order per seed and answer budget.

### Data and controls

Use 100 held-out multi-file tasks, 50 coding QA and 50 bug localization, balanced
across Python/C/C++/JS/Rust and docs-assisted tasks. Each requires evidence from
at least two files, with gold source paths and byte spans validated independently.
Use five seeds `10501, 10502, 10503, 10504, 10505` with identical tasks across arms,
paired per task and seed; task order and generation RNG fixed per seed. Split by
repository family, exclude training/reference contamination, check exact shared
32-byte windows against excluded benchmark/training streams as applicable per
AGENTS.md, and reject contaminated tasks before any score is observed. Freeze
source commits/tree hashes, snapshot hashes, gold labels, task pack SHA-256,
checkpoint hash, adapter code SHA, environment, and scorer before execution.
No hidden answer-bearing tests, fix commits, gold metadata or external retrieval
available to either arm. Include missing/ambiguous evidence negative cases and
report abstention separately. No post-result exclusions or threshold tuning.

| Arm | Repository evidence policy |
|---|---|
| A: Flat truncated prompt | Canonical sorted concatenation of allowed files with explicit path separators, truncated to remaining evidence allowance. |
| B: Surgical navigator | Same snapshot, task-directed model calls to list/defs/read/grep; no gold hints or external tools. Literal grep only. |
| C: Matched iterative flat control | Same planning/action slots as B, but requests return next contiguous chunks of the same flat ordering rather than targeted evidence. |

Freeze a total context limit of 2,048 bytes including system/task instructions,
planning/action syntax, response serialization/path headers, tool outputs and final
answer allowance of 384 bytes. Reserve 512 bytes for task/system framing, leaving
1,152 bytes for all planning/action/evidence bytes; reject tasks exceeding framing
budget before scoring. At most four retrieval calls (per-call effective cap is the
remaining evidence allowance, never above 2,048). In A, truncate the flat evidence
to the identical 1,152-byte allowance. In B/C, charge every call, metadata, error,
repeat and response, not just useful source. No external scratch memory, context
reset, uncharged planning or extra model calls. If an adapter requires a cap below
128 bytes, stop retrieval rather than constructing an invalid navigator.

For compute matching, preregister fixed upper limits on cumulative model-generated
bytes (including actions), forward calls, prefill byte positions and GPU FLOPs for
all arms using an unscored development fixture. Use identical causal evaluation
harness and record actual cost. Match B/C action opportunities and report A as the
requested one-shot baseline. For a scientific claim, compare B against both A and C
under the common budgets and require actual B GPU FLOPs and generated bytes to be
no more than 105% of the stronger control's aggregate cost, or run a separately
preregistered cost-matched control before claiming gain. Count index CPU cost and
cold/warm end-to-end latency; do not describe tool use as zero inference cost.
No GPU execution is authorized by this document.

### Metrics, hard gates and decision

Primary: task-level binary exact QA correctness (independent frozen rubric) or bug
localization correctness (correct file and gold byte-span overlap >= 0.5 IoU; also
report exact span match). Report per-task paired outcomes, macro score across the
two strata, each language, each seed, and abstention/false-positive rates. Secondary:
retrieval gold-span recall, useful evidence bytes, action count, truncation rate,
index build seconds/RAM, warm p50/p95, end-to-end latency and GPU compute.

Proposed preregistered pass thresholds (not results):

1. B macro accuracy improves by at least **10 percentage points** over the stronger
   of A and C; improvement positive on at least 4/5 seeds and neither task stratum
   regresses. Paired repository-cluster bootstrap (10,000 resamples, seed 10599)
   95% lower bound on improvement over each control must exceed zero. Apply
   Bonferroni-adjusted 97.5% two-sided intervals for the two primary comparisons.
2. Zero budget violations, filesystem escapes, tool-data-firewall violations,
   donor calls, tokenizer usage or model weight changes. No additional model
   parameters/KV architecture bytes. Actual existing KV usage reported.
3. Independently reproduce on a sealed, disjoint set of 40 tasks using the same
   five seeds, thresholds and budget; no reuse of failed first-use trials.
4. Before runtime integration/promotion: mandatory full final repo regression on
   exact candidate SHA/tree and supported platforms; flag-off parity, INT8 replay,
   0.0 prefix discrepancy across 100 probes, fw128 drift <= +0.01, five-pillar
   independent code/prose/instruction/math/calibration controls and Harbor-Bridge
   safety gates per AGENTS.md. No training is planned; if training is later
   proposed, enforce <=15% math raw-byte share and separately authorize it.
5. Warm p95 <50 ms per operation on a frozen representative repository on target
   hardware (record cold time separately); no performance or correctness claims
   based on synthetic fixture alone.

Falsify if any hard gate fails or effect threshold is missed. Preserve all raw
outcomes, failures, consumed trial identities, seeds, budgets, and SHA-256 receipts.
Do not retune on this evaluation set. If gains are absent, distinguish retrieval
recall failures, insufficient byte budget, model tool-selection failures and
control superiority before proposing a new preregistered experiment.

**ENGINEERING:** standalone tests only; full repository and native Windows
qualification not performed. **SCIENTIFIC:** unexecuted. **DEPLOYMENT:** not
performed or authorized. No inference gain, learning, retention or autonomy claim.
