# Phase 39c staged replay offline CPU preregistration

Freeze this protocol, source, fixtures and tests as a clean direct child of
`525fbc85b2d889c0d947928cff49f04c8b32043c`. Compare against clean annotated
`v3.4.0` at `e41639a2822961a3d417f062747e9cd4bc4a3f49`. Preserve the Phase 39
preflight, `-001`, and `-002` receipts.

## Policies and information boundary

The v2 grid includes a single full-budget wave at the default temperature
and top-p. Its train accuracy is the inclusive floor under the default
`accuracy_first` objective with zero allowed drop. This is a runnable baseline.
The historical verifier-first reference-answer selector from `-002` is
ineligible for the runnable grid because it uses reference grades for selection.
Preserve it as the release comparator and record both baselines.

Other policies use existing matched training profiles and candidate budgets
bounded by the full default training budget. The schedules are full static,
`[1, 2, 4, 8]`, `[2, 4, 8]`, and `[1, 3, 8]`, truncated below the budget and
followed by the full budget. Consensus requires 2 or 3 agreeing candidates
and a relative logprob weight share of 0.67, 0.85, or 1.0 among clean answers.
Select the highest-logprob candidate in the highest-weight group, then use
proposal order for ties. With no clean group at the cap, select by logprob.
For allowlisted online deterministic checkers, stop at a wave with any
passing candidate and choose the highest-logprob pass. At the cap without a
pass, choose by logprob.

V2 selectors receive logprob, hashed canonical clean answer identity when
available, and an online checker bit only for checker tasks. Reference
grades are downstream of the decision. Native v2 logging records the full
budget and grades only afterward for reference tasks. The same decision
function consumes prefixes in replay and live execution. Serial candidate
indices preserve each greedy or nucleus stream across wave boundaries.
V1 artifacts and logs use their original static inputs and policy rules.

## Synthetic replay and gates

Use seeds 5001 through 5005 and the frozen 60/40 task-ID split, 72 train and
48 held out. Keep the original synthetic trajectories, byte counts, grades
and historical comparator indices. To exercise v2 consensus, add simulated
answer identities before training. A correct candidate emits the shared
task answer identity. Incorrect candidates emit one of eight task-specific
wrong identities assigned by a hash of the task, profile and draw index.
Only the existing positive consistency signal without an observed loop
exposes an identity. These fabricated answer identities model agreement;
they carry no evidence of native model accuracy and the selector never
receives the target identity, task ID, or reference grade.

Keep the three exact held-out thresholds from `-002` against the historical
default: accuracy at least default minus 0.05, decoded bytes at most 75% of
default, and strictly more correct answers per 1,000 decoded bytes. Require
all three on at least four of five seeds. Report the separate runnable
baseline so the accuracy floor and release comparator remain auditable.

Engineering requires bare offline `pytest -q`, standalone maximum prefix
difference exactly 0.0 across 100 probes, 20 exact native probes per seed,
bit-exact INT8 re-export and staged replay, no held-out selection leakage,
zero donor forwards, and byte-identical flag-off outputs and ladder ledger
against `v3.4.0` with fixed clock and Git provenance. Compare the actual
staged CLI candidate prefix digest, selected raw bytes and logprob, grade,
and spent bytes with simulation on an independently recorded full native
stream for each seed.

Run once offline with one CPU thread and fresh external output:

```sh
python benchmarks/phase39_staged_replay.py --baseline /path/to/v3.4.0 --out /external/phase39c.json
```

Record the source-bound intent before scoring and preserve the complete
receipt, including failures, in `evidence/phase39-dream-replay-dev-003.json`.
