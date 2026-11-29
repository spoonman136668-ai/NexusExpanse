# Phase 30 evaluation ladder CPU preregistration

Base is annotated v2.7.0 at `01e0ea3ac134789fd22d18c81443ff1b16641681`.
Commit this protocol, the fixture, implementation, scorer and offline tests together
as a direct child of the release commit before running qualification. Run
`python benchmarks/phase30_eval_ladder.py --out /absolute/external/path/phase30.json`
from that clean commit. The scorer records the source tree, protocol hash and fixture
hash before decoding. Publish the gate result, including failures, in a follow-up commit.

## Fixed qualification

- Use the 12 handwritten records in `benchmarks/fixtures/phase30_eval_ladder.jsonl`.
  Cover six suites, all five LiveBench categories and both HLE answer forms.
  All 36 labeled positive and negative grader checks must agree exactly.
- Use the existing seed-42 default model on CPU, one Torch thread, deterministic
  algorithms, INT8 export, and always-wake with episodic memory bypassed.
  At K=1 and K=8, run the CLI twice on the exported archive and once on a
  re-export of its restored INT8 state. Scoreboards, selected and greedy bytes,
  and digests of every proposal and log probability must match at each budget.
  Exclude timing from replay comparisons and the archive hash from comparisons
  across export and re-export. Require exact restored state and 0.0 probability
  difference. Require the K=8 scalar greedy lane to match K=1 byte for byte.
- Append all six reports to one empty ledger. Every row must match its compact CLI
  summary and bind the exact Git commit, fixture SHA-256 and relevant archive SHA-256.
- Instrument candidate-cache appends. Require K=1 to have zero batch appends and
  K=8 to enter seven sampled lanes with CPU greedy on its scalar cursor. Require
  zero donor forward calls. Run the existing 100-seed scalar prefix probe on the
  first prompt and two forked seven-lane caches on every prompt. Compare three
  common steps and lane zero across two later steps while its neighbors diverge.
  Require both maximum differences to be exactly 0.0.
- Run the full bare `pytest -q` suite offline. The integration suite covers
  Hub-shaped fixtures, balanced export, and the exact 32-byte exclusion firewall.

Every listed check is required. There is no minimum synthetic model score or
required improvement from K=1 to K=8. This gate concerns deterministic engineering
behavior. Public benchmark performance and model quality remain unmeasured.

## Score and export definitions

`eval-ladder` emits a fraction correct per suite. Tier and overall scores average
the populated suite scores equally. Each object includes passed, total graded,
and unsupported counts. Ungraded groups have a null score. The verifier selects a
passing candidate first, with summed log probability as the tiebreaker. Every
task uses the shared search engine at temperature 0.7 and top-p 0.9 with base seed
42 and per-task offsets of 64. Both `--always-wake` and `--no-episodic` enable
shared-prefill batching for compatible snapshots. The ledger records aggregate
scores, configuration, throughput, and provenance in one JSON line per run.

The Hub exporter pins dataset revisions, takes the same number of rows per
suite, and round-robins LiveBench categories and HLE answer forms. A seeded hash
orders IDs within each group, with gradeable rows first. It reports unsupported
coverage and retains the selected prompts and references for corpus exclusion.
HumanEval uses only complete official assertion suites convertible to the bounded
`python_fn` interpreter. Source code is parsed as data. Opaque LiveBench coding
cases remain unsupported. HLE uses text-only exact normalized responses.
GPQA and HLE require access to their official gated Hub repositories.

Export a private local pack with
`python scripts/fetch_eval_ladder_jsonl.py --out ladder.jsonl --per-suite 8 --seed 42`.
Run it with
`python -m nexus_expanse.cli eval-ladder --snapshot model.pt --tasks-jsonl ladder.jsonl --device cpu --candidates 8 --always-wake --no-episodic --ledger-jsonl ladder-ledger.jsonl`.
Pass the same `ladder.jsonl` to `scripts/prepare_distill_corpus.py --exclude-jsonl`
when preparing distillation streams.
