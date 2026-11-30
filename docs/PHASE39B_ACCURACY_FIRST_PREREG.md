# Phase 39b accuracy-first offline CPU preregistration

Freeze this protocol, objective implementation, tests, and gate as a clean
direct child of Phase 39's first qualification receipt
`056d932b087a09ad313d0d93bc859c728bcfc4c2` before scoring any seed.
The published comparison baseline is annotated `v3.4.0`, dereferenced to
`e41639a2822961a3d417f062747e9cd4bc4a3f49`. Preserve the Phase 39 preflight
and `-001` receipts.

## Selection

Use the unchanged synthetic histories, grid, observed profiles, and seeded
60/40 task-ID split from Phase 39 for seeds 5001 through 5005. One replay log
is the optimization scope. To qualify a specific suite or family, supply
its replay history separately. No held-out labels, lengths, or features
participate in training selection. Construct the grid on the 72 training IDs,
using only profiles observed on all training IDs and legal candidate prefixes.

The default `accuracy_first` uses the default policy's training accuracy
less `max_accuracy_drop` as an inclusive floor. Select by lowest training
decoded bytes, then highest training accuracy, smallest K, and lexical
profile name (the compact JSON array of temperature and top-p). If no policy
meets the floor, retain the highest-accuracy training ties and apply the
same ordering to them. Remaining exact ties use frozen grid order. The gate
invokes the default CLI with a zero allowed drop. The explicit `efficiency`
objective retains the original Phase 39 ranking and tie order.

## Qualification

A seed meets the scientific criterion only if all three hold on its 48
held-out task IDs:

1. Policy accuracy is at least default accuracy minus 0.05.
2. Policy decoded bytes are at most 75% of default decoded bytes.
3. Policy correct answers per 1,000 decoded bytes strictly exceeds default.

Require at least four of five seeds. Compute comparisons with exact integer
arithmetic. Keep the default verifier-first baseline and count all decoded
candidate bytes, including failed candidates. The gate uses synthetic replay
histories. Native runs exercise engineering parity.

Require bare offline `pytest -q`, exact INT8 re-export and policy replay,
zero donor forwards, 20 exact native prefix probes per seed, exact 0.0
maximum difference over 100 standalone prefix probes, provenance and
holdout-label isolation checks, valid native logs, and byte-identical
flag-off CLI and ladder ledger output against clean `v3.4.0` under fixed
clock and Git provenance. Use the same native fixtures and controls as
Phase 39. Report engineering and scientific verdicts separately and require
both to pass for release.

Run once offline with a single CPU thread and a fresh external output:

```sh
python benchmarks/phase39_accuracy_first.py --baseline /path/to/v3.4.0 --out /external/phase39b.json
```

Record the pre-scoring intent and preserve the result as
`evidence/phase39-dream-replay-dev-002.json`, including any failures.
