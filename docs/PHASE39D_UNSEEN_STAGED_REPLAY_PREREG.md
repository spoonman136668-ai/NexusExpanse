# Phase 39d unseen-seed staged replay preregistration

Freeze this protocol and runner as a clean direct child of
`3225c8d50feb9fef8dee733347ff9d123e2b5027` before any scoring.
Use annotated `v3.4.0`, dereferenced to
`e41639a2822961a3d417f062747e9cd4bc4a3f49`, as the flag-off baseline.
The staged policy implementation, optimizer grid, synthetic histories,
answer-identity adapter and test suite are unchanged from Phase 39c
`cef55ba7b7f759c78b595fd6adacc5a812cf3d7c`. Preserve all prior receipts.

Run exactly once on unseen seeds 5101, 5102, 5103, 5104 and 5105.
Use each seed's existing task-ID-separated 60/40 split with 72 training
and 48 held-out tasks. Invoke the default CLI, which selects the
`accuracy_first` objective with `max_accuracy_drop=0.0`, on training
IDs only. Score its chosen policy on the held-out IDs. Compare against
the runnable reference-blind full-budget policy at the default profile.
Record the oracle verifier-first pass@K ceiling separately as descriptive
context. The oracle has no role in the qualification verdict or selection.
The benchmark uses synthetic histories with simulated answer identities.

A seed passes if all three conditions hold on its 48 held-out IDs:

1. Staged correct count is at least runnable baseline correct count.
2. Staged decoded bytes are at most 75% of runnable baseline decoded bytes.
3. Staged correct answers per 1,000 decoded bytes strictly exceeds the
   runnable baseline rate.

Require four of five seeds. Evaluate thresholds with exact integer
arithmetic. Count all decoded candidate bytes, including failed candidates.

Retain Phase 39c's engineering requirements and require flag-off parity on
all five seeds. Check zero donor forwards, bit-exact INT8 re-export and
policy replay, exact live-to-offline staged proposals and decisions,
held-out label isolation, native log provenance, the runnable baseline
in the grid, 20 exact native prefix probes per seed, maximum prefix
difference exactly 0.0 over 100 standalone probes, and a clean bare
offline `pytest -q` run. Verify byte-identical flag-off CLI and ladder
ledger output at fixed clock and Git provenance against `v3.4.0`.
Require an engineering and scientific double pass for release.

Run offline with one CPU thread and a fresh external output:

```sh
python benchmarks/phase39_unseen_staged_replay.py --baseline /path/to/v3.4.0 --out /external/phase39d.json
```

Create a SHA-bound intent before scoring and preserve the complete outcome,
including failures, as `evidence/phase39-dream-replay-dev-004.json`.
