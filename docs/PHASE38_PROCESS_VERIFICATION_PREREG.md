# Phase 38 offline CPU preregistration

Freeze implementation, fixtures, tests and this protocol as a direct child
of `v3.3.1` (`fafde935db10c2d499a0b691e114025b10885dac`) before scoring.
Record every result from the first freeze. Preserve that receipt if a
correction requires a successor freeze.

Run offline with one OpenMP and MKL thread and deterministic CPU PyTorch.

```sh
python benchmarks/phase38_process_verification.py \
  --baseline /absolute/path/to/v3.3.1 \
  --out /absolute/external/phase38.json
```

## Criteria

- Run seeds 4901 through 4905. On each seed require 3/3 valid bounded
  Python functions, 4/4 unsafe functions rejected, 2/2 wrong results
  rejected, an infinite loop stopped by the step cap and a worker stopped
  by the parent deadline when the test temporarily sets it to 1 ms.
- Each seed supplies an identical eight-proposal pool to
  `search-verified`, `eval-livebench` and the GSM8K, MATH-500 and LiveBench
  math tasks of `eval-ladder`. The highest-logprob proposal has an
  incorrect equation and final answer. Three lower-logprob proposals
  vote for a consistent correct answer. A fourth internally consistent
  proposal has higher individual logprob than any of those three and a
  different final answer. Require correct process selection in all five
  task invocations on at least four seeds, and a strict improvement over
  choosing the highest logprob from the identical pool. The synthetic
  proposal stream substitutes only for model sampling.
- Run 20 independent native prefix probes per seed using the Phase 34
  exact comparison against both alternate suffixes and the isolated
  prefix. Require 0.0 maximum difference across all 100 probes,
  byte-identical INT8 snapshot re-export on all five seeds, and zero
  donor forwards. Require bare offline `pytest -q` to pass.
- On seed 4901 compare unflagged `search-verified`, `eval-livebench` and
  `eval-ladder` stdout with the release, including the ladder ledger.
  Hold timing and Git source provenance constant during this byte
  comparison. Require exact output and zero donor forwards.

## Runtime contract

The existing supported single-return path keeps its original interpreter.
Extended function bodies run through a plain-data AST interpreter in an
isolated Python child with an empty temporary directory. Only allowlisted
syntax, pure builtins and specific plain-data methods are available.
There is one matching function, no callable objects in fixtures, bounded
values and AST depth, a 12,000-step per-case limit and a 1-second parent
deadline across the worker. POSIX workers also set CPU and file limits.
Expected values are compared outside the interpreted function scope.

`--process-verify` enables scratchpad decoding for arithmetic search,
GSM8K, MATH-500 and LiveBench math. It checks explicit equations within
one leading, closed `<think>` block using bounded exact-rational AST
arithmetic. It ranks candidates with a usable answer by fewest false
equations, then by presence of a true equation. Within the best tier it
groups normalized final answers and sums their relative logprob weights.
It chooses the highest-logprob representative of the winning answer.
Exact vote ties use proposal order. If no final answer can be extracted,
the highest-logprob proposal supplies the failed grade. The selector
receives proposal bytes and logprobs only. The ordinary reference grader
evaluates exactly the chosen answer after selection. Process opt-in
fixtures measure selection under known distractors.

## Determinism and bounds correction

Preserve the first freeze `514e452d320565cd6e99a4836c527c35684b4764` and its
full receipt. This successor freezes a fixed worker hash seed for string-set
iteration, explicit candidate byte bounds and checks for adjacent equations
in a chain. The worker uses a sanitized environment, safe import paths and
an empty working directory. Rerun the same five seeds, fixtures, thresholds
and release comparison with a fresh output. The successor runner requires
the first freeze as its parent.

## Live-parser correction

Keep the first two receipts. Freeze the live-parser change as a direct child
of the published Phase 38 evidence tip `d2cdcc63961ffdfde046de0a926cbdabc087f2f6`.
Update only the runner's checkout binding for this successor. Reuse the
same fixtures, seeds, thresholds, and flag-off release comparison.
The opt-in selector now extracts numeric equations from plain prose as
well as tagged scratchpads. Regression cases cover calculator tags, inline
arithmetic, basic numeric LaTeX, symbolic assignments, deduplication, and
final-answer markers inside a line.

The first live-parser freeze is
`cda0673a04fee6caf4dffbcc587d256fce5870fe`. A broader symbolic-boundary
check found that the numeric suffix of some algebraic expressions, such
as `x-2 = 4`, could be scored. Freeze the boundary correction and its
regressions as a direct child of that commit. Retain the first run and
rerun the gate unchanged in a fresh output.
