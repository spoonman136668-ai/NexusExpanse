# Phase 35 high-yield distill packing and real-task STaR CPU protocol

Freeze this protocol, the implementation, the fixture generator, and the
regression tests in one direct child of annotated `v3.0.1`
(`36f09b33ac0e749f2dea512990c78f4e7e3d84e1`). Score the clean frozen commit
against a clean detached checkout of that base. Publish every seed and any
failure in a follow-up evidence commit. Keep the first result if further
engineering requires a new run.

Use Python 3.12 with the repository CPU workflow's PyTorch 2.10.0 and local
NumPy and pytest. Put that environment's executables on `PATH`. Use a CPU-only
offline shell with one OpenMP and MKL thread. The runner uses deterministic
PyTorch algorithms and one PyTorch thread for measurements. It runs bare
`pytest -q` from the frozen checkout. No dataset downloads or donor models
are required.

```sh
python benchmarks/phase35_real_task_distill.py \
  --baseline /absolute/path/to/v3.0.1 \
  --out /absolute/external/phase35.json
```

## Acceptance criteria

Use all five fixed seeds from 4601 through 4605. Every seed and every
criterion must pass.

- For each seed generate 2,203 deterministic source rows with two seeded
  exclusion matches, one duplicate, and a shared template on every fourth
  clean row. Use the actual release packer with an uncapped eval target and
  one union of the two holdout files. Use the Phase 35 packer with the same
  800,000-byte total cap, a 32,000-byte eval cap, a 2,203-row scan limit, and
  two repeatable exclusions. Require more training bytes and an exact
  capped-to-baseline train/eval ratio multiplier of at least 4. Require
  nonempty evaluation within the cap, two contaminated rows and one
  duplicate rejected, matching manifest file sizes and hashes, and zero
  shared 32-byte windows between train, eval, and each exclusion. The
  independent verifier scans literal exclusion bytes and the decoded fixture
  references. Both arms must report zero donor forwards.
- For each seed pass a labeled local JSONL pack to `harvest-verified` through
  the normal CLI. Supply deterministic byte proposals at the decoder
  boundary, then use the actual eval-ladder graders, search verification,
  independent re-verification, packing, and file publication. The fixture
  covers GSM8K integers, MATH-500 fractions, bounded HumanEval Python and
  official-style LiveBench AIME. Twelve proposals contain seven passes and
  five failures. A separate unsupported LiveBench row must be reported.
  Require 7/7 passing traces in exact byte order with 5/5 failing proposals
  rejected. With the firewall, require 5/5 eligible passing traces,
  rejection of the same five failures plus the two holdout matches, and
  zero shared 32-byte windows. The two holdout matches exercise both decoded
  reference content and a window across a trace join. Verify audit offsets
  and content hashes and require zero donor forwards in both arms.
- Create one seeded 32-wide, 32-byte-context native INT8 snapshot per seed.
  Require bit-exact restored runtime state and exactly `0.0` probability
  parity, including round-trip cursor behavior. Record whether the
  serialized archive is also byte-identical after re-export. Run 20 prefix
  probes per seed against two differing suffixes and the isolated prefix.
  Require a maximum probability difference of exactly `0.0` in all 100
  probes. Guard the native and harvesting work against any donor forward.
- On the seed 4601 archive compare legacy built-in and unlabeled LiveBench
  harvest commands to the base, fixing the timing clock. Require identical
  stdout, binary, and audit bytes. Compare the small default packer's stdout
  and artifacts byte for byte with a single exclusion. Require an exit code
  of zero and all tests passing in bare offline `pytest -q`.

These fixtures measure packing yield, exclusion, grader fidelity, and
runtime invariants. Official benchmark accuracy and downstream STaR
training gains are outside this gate.

## CLI and receipt contracts

```sh
python scripts/prepare_distill_corpus.py --input-jsonl reasoning.jsonl \
  --out-dir distill --size-mb 64 --eval-cap-mb 2.0 --max-rows 500000 \
  --exclude-jsonl eval_ladder_pack.jsonl --exclude-jsonl livebench_official.jsonl

python -m nexus_expanse.cli harvest-verified --snapshot model.pt \
  --tasks-jsonl training_tasks.jsonl --out-train-bin star.bin \
  --out-jsonl star.audit.jsonl --exclude-jsonl eval_ladder_pack.jsonl
```

The packer keeps whole records. Its eval limit is the smaller of the
original holdout target and the hard decimal-MB cap, which defaults to 2.0
MB. The row limit defaults to 500,000 and applies to local and streaming
sources. The existing manifest schema and field types are preserved.
With one exclusion, `exclusion.sha256` is that file's SHA-256. With
multiple exclusions it is the SHA-256 of the concatenated 32-byte binary
file digests in flag order. The row count is the sum across the files.

Use an explicit `suite` field on eval-ladder-format training rows. The
harvester accepts all independently passing proposals in generation order
for GSM8K, MATH-500, HumanEval, and LiveBench. It retains the full
continuation, including a leading `<think>` block when present, and
reports unsupported rows separately. Candidate bytes are independently
graded using the same leading-delimiter handling as search. The JSONL
firewall checks held file bytes and decoded references, including windows
across joins in the training output. An excluded proposal is counted as
rejected and in the `excluded` subtotal. The built-in training pool and
unlabeled LiveBench training files keep their best-candidate behavior.
`--builtin-dev-suite` and `--out-train-bin` are aliases for
`--builtin-train-suite` and `--out-bin`.
