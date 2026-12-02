# Phase 55 standalone epistemic memory

## Local interface

Use `epistemic-ingest --store claims.sqlite --claims-jsonl claims.jsonl` and
`epistemic-query --store claims.sqlite [--entity ENTITY] [--attribute ATTRIBUTE]`.
Queries return per-claim status, root ID, independent source count, source
calibration and a separately bounded attributed text block. Each JSONL record
supplies the ten claim fields. Use an ISO date or datetime and a string,
finite number, boolean or null value. A citation names the other record's
`origin_ref`. Multiple claims from an origin must agree on that origin's
parent. Unknown parents remain shared root identifiers and must be recorded
before they can supply a quorum vote. Cycles contribute zero independent roots.
Duplicate identical claim IDs are idempotent.
Conflicting definitions roll back the batch.

For `ast_math`, add an `evidence` string with a single integer arithmetic
expression. For `python_sandbox`, supply a plain zero-argument
`def claim_value():` definition. The existing bounded local sandbox compares
the return value to the typed claim. The operator supplies both verifier
evidence and source-tier assignments. A passing verifier establishes the supplied
computation. Real-world source identity and correspondence to the described
entity require external custody.

Hard-verifier results come first. A unique passing result or uncited primary
record resolves the group. Competing credible independent reports remain
disputed where no unique hard or primary result resolves them. A Tier 2 quorum
requires two distinct source IDs and roots. New sources are eligible. A source
with a recorded miss is excluded from quorum promotion. Resolutions come from
hard checks or independent hard or primary anchors. Repeated assertion values
by the same source for one entity and attribute contribute at most one
calibration outcome each. Agent opt-in uses a read-only lookup for entities
mentioned in the task. It inserts complete attributed records as byte
observations within the existing prompt limit.

## Frozen offline CPU gate

Freeze the implementation, fixtures, protocol and tests in one child commit
of v3.12.0 before scoring seeds 6701–6705. Each seed draws one integer and
shuffles the order of otherwise identical synthetic evidence scenarios. Score
every labeled claim after ingest and late authoritative resolution. Include a
single report, a ten-report citation cascade, genuine corroboration, conflicting
credible reports, late primary resolution, and genuine and false deterministic
computations. Check the interim statuses before late resolution. Parse the rendered
sections and compare every row's label and complete attribution. Each seed must
reach 100% classification and attribution, with zero false cascade promotions.

From a fixed raw-byte INT8 snapshot, compare replay bytes and log probabilities
before and after independent restoration at each seed and require zero donor
forwards. Require exact serialized INT8 re-export, 100 standalone probes with
maximum prefix difference 0.0 and normalized byte-for-byte CLI release parity
on `verify`, `agent-run` and `generate` with default epistemic options.
Hold the released snapshot and inputs constant and exclude measured timing
and git commit fields. Minimum pass is 4/5 seeds with 5/5 the target, plus all
shared checks. The final audit commit must also pass the bare offline
regression suite. Scope is deterministic policy behavior on synthetic claims.
