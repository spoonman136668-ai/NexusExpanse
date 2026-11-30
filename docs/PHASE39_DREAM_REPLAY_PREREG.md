# Phase 39 — Dream-RSI offline replay policy (DEV preregistration)

Freeze this protocol, implementation, fixtures, tests and benchmark together
as a direct child of the published v3.4.0 source commit
e41639a2822961a3d417f062747e9cd4bc4a3f49. The release tag must resolve to that
same commit before qualification. No accepted-ref mutation or release promotion
is authorized by this development gate.

Pre-scoring provenance amendment: the initial pin named a superseded release
candidate. The recorded preflight stopped before scoring any seed. This
amendment aligns the pin with the published annotated v3.4.0 tag.

## Frozen hypothesis and controls

A compact weight-free selection policy trained exclusively on 60% of unique
task IDs can improve held-out correct answers per 1,000 decoded bytes over
the recorded unoptimized default search-verified policy (K=16, temperature
0.7, top-p 0.9, existing verifier-first selection) on at least four of five
fixed seeds 5001..5005. Each seed contains 120 synthetic tasks and two
observed 16-candidate sampling profiles. These are simulated histories, not
real model-generated benchmark answers. The recorded baseline is allowed
the existing reference-first selection advantage; the learned selector
never sees the grades during selection. All decoded bytes, including failed
candidates, count toward cost.

The split uses the hash of the seed and stable task ID, 72 training and
48 held-out tasks per seed. Repeated task IDs cannot cross the split.
Matched profile rows must have one source SHA, the same snapshot and the
same grading/decode-context digest per task. No missing-profile simulation,
no invented candidate trajectories, no retraining after seeing held-out
results. Optimize exactly the fixed grid in dream_replay.py on training
IDs, using correct/byte, then correct count, then lower byte cost, then
stable enumeration order. Evaluate the winning policy and default once on
held-out IDs. A strict efficiency win is measured by integer cross
multiplication; an alternate pass@1 win requires higher correct count
and equal or lower bytes. No gain from a failed engineering gate counts.

The consistency score is true-equation presence minus false-equation
count on arithmetic scratchpads; candidate score is average byte logprob
plus weighted consistency, minus loop and repetition penalties. Loop
flags are actual self-monitor repeating-byte or hidden/entropy-collapse
alerts. Repetition is repeated four-byte-window fraction. These two
penalties rerank completed candidates; they do not pretend to truncate
decoding or implement a counterfactual sampling-time repetition penalty.
Temperature and top-p are chosen only among actually observed profiles.
The policy changes K and sampling parameters at runtime; it does not
update model weights. Synthetic policies require explicit fixture-only
opt-in, and must not be promoted as native reasoning gains.

## Engineering gates

* Unit tests and full bare offline pytest -q must pass at the exact
  frozen SHA, with no source drift. Preserve prior releases and branches.
* Per seed, run actual CPU native INT8 snapshot re-export and compare
  policy-enabled eval-ladder output and proposal digests across two
  original and one restored run with fixed clock. Include actual
  eval-ladder and search-verified replay logging and validate rows.
  Also exercise policy-enabled eval-livebench and search-verified.
  No model-generation quality claim follows from these parity checks.
* Run 20 exact native prefix probes per seed (100 in total), plus
  benchmarks/prefix_causality_dev.py (100 seeds, its existing tolerance).
  Require exact 0.0 max difference on all 100 native probes and zero
  failures in the standalone script. Zero donor forwards.
* Compare unflagged search-verified, eval-livebench and eval-ladder
  stdout and ledger bytes against the clean v3.4.0 source at seed 5001,
  controlling clock and Git provenance as in the Phase 38 protocol.
* Require SHA-bound replay log, artifact checksum, source SHA, trace
  source SHA, split hashes, and repeated CLI artifact equality.
* Baseline logging and policy application are separate invocations.
  Phase 39 policy scope is single-turn; do not alter agentic tiers.
* Negative controls: held-out label inversion cannot alter the chosen
  config or training metrics; reject duplicate task/profile, mismatched
  contexts, unobserved profiles, tampered artifacts, wrong snapshots,
  synthetic policy without explicit opt-in and label-bearing selectors.

## Execution and custody

Use clean native CPU worktrees at the frozen source and v3.4.0, installed
local dependencies, no dataset/network fetch, one CPU thread and deterministic
PyTorch. Run once with a fresh external output:

    python benchmarks/phase39_dream_replay.py --baseline /path/to/v3.4.0 --out /external/phase39.json

The runner records an exclusive intent, exact source and protocol/fixture/
benchmark digests before scoring, captures the full regression log, and
writes per-seed results including all failures. Do not retry an uncertain
or consumed intent. If a correction is necessary, preserve the first
receipt and use a separately authorized successor freeze. No real-world
learning, autonomous RSI, or production deployment is inferred.
