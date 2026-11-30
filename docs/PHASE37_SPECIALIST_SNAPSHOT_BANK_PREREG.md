# Phase 37 specialist snapshot bank CPU protocol

Freeze this protocol, implementation, fixture generator and tests in one
direct child of annotated `v3.2.0`
(`87b756b944b7ded9de89de1573ddc45303470b7f`) before scoring. Run from the
clean frozen commit with a clean checkout of that release. Preserve and
publish the first result even if any condition fails.

Use offline CPU PyTorch 2.10.0 with deterministic algorithms and one
OpenMP, MKL and PyTorch thread per seed worker. The runner executes bare
`pytest -q` and at most two seed workers concurrently.

```sh
python benchmarks/phase37_specialist_bank.py \
  --baseline /absolute/path/to/v3.2.0 \
  --out /absolute/external/phase37.json
```

## Frozen fixtures and criteria

- Use seeds 4801 through 4805. Generate 256 independent training records per
  domain and 10 held prompt/target pairs per domain. Use numerical
  expressions, bounded Python function text, and short descriptions as the
  math, code and prose fixtures. Require zero shared 32-byte windows across
  the three training corpora and between training and held bytes. Record
  each partition's SHA-256. Route on the held prompt alone and score only
  its reserved continuation. Pool by target-byte count.
- Train independent native 32-wide, two-layer, 48-byte-context Monarch
  specialists and a joint monolith. Use 128 AdamW updates at learning rate
  0.004 and weight decay 0.01. Every update uses four shuffled blocks per
  active domain. The joint model trains on all three domains with matched
  per-domain block counts. Export each model as a native unified INT8
  snapshot and record the exact restored neural hash and byte-identical
  INT8 re-export. Use always-wake and bypass episodic memory in all
  likelihood and inference comparisons.
- Pack math and code into a two-member bank, then add prose in a new
  manifest using the original two snapshots. Require per-seed exact 0.0
  routed BPB change for both earlier domains and their pooled BPB.
  Require unchanged original snapshot and neural pins. For each seed the
  routing criterion is at least 80% accurate expert selection and strictly
  lower pooled held BPB than each of the three fixed specialists. Require
  the routing criterion on at least four seeds and at least 80% accuracy
  across all 150 examples. Report joint monolith BPB as a comparison.
- For each seed run the real `eval-ladder` CLI and require a persisted
  ledger pinned to the freeze commit, the task pack, the bank, and each
  routed snapshot and neural state. Require two byte-identical bank
  generation replays on each domain with fixed timing, matching direct
  generation using the selected archive. Run 20 prefix probes with
  independent RNG seeds per seed after routing, against two suffixes and
  the isolated prefix. Require exactly 0.0 difference across all 100
  probes and zero donor forwards.
- With the first seed's snapshot, compare exact stdout from `generate`,
  `eval-livebench` and `eval-ladder` against the release without bank flags.
  Require identical ladder ledger bytes. Fix the clock and provenance to
  the same values for this differential comparison. Separately require real
  freeze-commit provenance for bank-mode ledger rows and a zero exit code
  for bare offline `pytest -q`.

These synthetic fixtures qualify CPU routing, immutable snapshot extension,
replay and provenance. The bank's sequential model lifetime is exercised
with a weak-reference regression test.

## Bank and CLI contract

```sh
python -m nexus_expanse.cli pack-specialist-bank --out bank.json \
  --specialist math=math.pt --specialist code=code.pt --specialist prose=prose.pt
python -m nexus_expanse.cli generate --specialist-bank bank.json \
  --prompt-text 'What does this function return?'
python -m nexus_expanse.cli eval-ladder --specialist-bank bank.json \
  --tasks-jsonl tasks.jsonl --ledger-jsonl scores.jsonl
```

The manifest uses schema `nexus-specialist-bank-v1`. It records a default
member and a sorted name-to-member map. Members are native unified
snapshots in the format supported by `generate`. Each member has its
verified exact archive SHA-256 and restored neural state SHA-256. Paths
are relative to the manifest where the platform supports that. The packer
verifies each member before atomically publishing the manifest. During
routing, each used member must match both hashes. Before generation or
search the selected file is read again with its archive pin.

Default `prompt_bpb` routing gives the first prompt byte eight common
bits, then scores each subsequent byte with the forecast from the earlier
bytes. It resets the scoring cursor, disables adaptation, and leaves
external Engram input for the downstream decoder. It discards each model
before examining the next. Lowest BPB wins, with ties preferring
`--default-specialist` or the first name in lexical order. Downstream
decoding uses the selected snapshot with its original cursor and flags.

Explicit routing checks task category first and suite second when both
exist. `generate --route-mode explicit --route-domain NAME` supplies an
optional match. Explicit matches record an empty BPB map. Unmatched labels
use prompt BPB. Native Tier 3 rollouts route once using the initial task
prompt and keep the chosen archive throughout the rollout. Scripted
rollouts use their pinned action file. Bank-mode ledger rows include a
routing entry for each model-driven task.

## Frozen engineering correction

The first freeze is `758389cffb373f63149a539155aba7a91546d999`. The first
run and its verdict are preserved. Its focused tests found a runtime-reader
reference cycle that retained the prior specialist, and a LiveBench
counter that still expected the old result shape. This direct successor
freezes both corrections and also checks consecutive serial candidate
lifetimes. Rerun the same seed list, fixtures, comparisons, thresholds and
full offline suite with a fresh external output. The corrected runner
requires this first freeze as its parent and the original release as the
comparison point.

## Frozen fixture correction

The first correction is `a67854a0c394325dbf37963f0d728791fe61a423`.
Neither earlier run produced routing scores. Their prose sampler exhausted
its candidate budget because repeated training phrases collided with
held prose under the registered 32-byte filter. Before any training or
scoring for this successor, reserve separate color and place words for
held prose while retaining the prose sentence format and filtering every
held record against all training windows. Validate fixture counts and
disjointness without training a model. Keep the seed list, math and code
fixtures, train recipe, comparator and verdict thresholds unchanged.
Also correct the lifetime test's expected count to include the explicit
member verification ahead of the three serial candidates. Preserve measured
routing results in the receipt if a later engineering check fails. Preserve
both earlier results and rerun the full offline gate from this new freeze.
