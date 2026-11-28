# Phase 25 offline adapter and distillation preregistration

The base is `beba8ba07ae27692c228b70e877e529c3ad2ec9b` (`v2.3.0`). Commit 1 freezes the adapter, packager, handwritten fixtures, harness, and this protocol. Run `benchmarks/phase25_official_livebench_adapter.py --out <fresh-external-path>` from that clean commit. The harness binds its result to the exact source commit, tree, and digest of this protocol before execution. Commit 2 records the complete result.

## Engineering criteria

- Export 12 local LiveBench-shaped rows, keeping their question IDs, categories, release dates, prompts, and answer metadata. The export manifest must bind the exact JSONL bytes and report counts by release and category. The optional Hub fetch is outside the offline benchmark and tests.
- Grade seven supported fixtures spanning all five categories. All seven known answers must pass, all seven wrong answers must fail, and all seven unterminated scratchpads must fail with `unterminated think block`. The other five rows must appear as unsupported with explicit reasons and their original identifiers. Their fixed IDs are `proof`, `opaque-code`, `zebra`, `join`, and `future-instruction`.
- With seed 2501 and a 12,000-byte cap, pack the 20 local distillation records into two nonempty streams. Reject both injected records, including the one whose answer came from an unsupported coding row. Require zero exact shared 32-byte windows for train versus eval, train versus exclusions, and eval versus exclusions. Verify the emitted file SHA-256s. Offline regression tests also exercise cross-record joins and FUSE publication without hard links.
- Use those exact streams for two CPU training updates after `train --init-snapshot`. Verify that the input snapshot digest is bound, fresh-process restore matches, and all export and cold-evaluation parity differences are `0.0`. Export INT8 and run `eval-livebench --tasks-jsonl --allow-think --always-wake --no-episodic` at one candidate with a 16-byte global limit. Require all five categories and the same unsupported IDs and reasons. Accuracy from this tiny integration model has no pass threshold.
- Require zero donor forward calls and 0/100 strict failures in the scored prefix perturbation probe, including maximum difference `0.0`. Final qualification also requires bare offline pytest with zero failures, skips, or warnings, the legacy prefix benchmark with 0/100 failures, strict Git object checks, and a clean diff check. Preserve protected refs.

## Scope

The upstream schema and task routing were inspected at LiveBench source commit `1d1006a0d10ece52c2e706f8a208a659b5bbb96f`. Fixtures are authored locally. The benchmark measures adapter correctness and data separation. Scientific qualification, official LiveBench scoring and rank, and improvement from distillation are outside its scope.
