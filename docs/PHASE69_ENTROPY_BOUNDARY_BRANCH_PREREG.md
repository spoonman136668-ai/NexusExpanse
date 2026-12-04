# Phase 69 CPU preregistration

Phase 69 tests whether deferring candidate forks saves decode work at fixed verification accuracy. This is a development gate against Phase 65 commit `54c243dfbffe9a9f3efff72e38706d9640ffb7b0`.

## Design

- Compare standard K=8 verified search to K=8 entropy branching at 1.0 bit, with structural-boundary gating. Use CPU, single-threaded deterministic PyTorch, always-awake decoding and episodic memory disabled. Run both arms on native dense INT8 and native Phase 65 boundary INT8. Alternate arm order by seed.
- Ten fixed byte prompts cover prose (4), code (3), non-math instruction (2), and math (1). Math is 10% by actual prompt and answer bytes. The runner commits the exact prompts and answers. The two small positional model fixtures deterministically emit a predictable `Answer: ` wrapper, an ambiguous eight-choice label, and a newline. Neither model receives answer labels for the tasks. Grading occurs after generation. These deliberately constructed snapshots measure decode work and verifier coverage in a controlled regime. They cannot establish performance on trained models or a generalist promotion gate.
- Seeds are 8101 through 8105. Each task uses `seed + 64 × task_index` for both arms. The byte limit is 10 and the verifier receives the standard completed draft. Candidate 0 is compared separately to unmodified K=1 search, on both raw output and its accumulated log probability.
- Decoded bytes count work after prompt prefill, including stops. Shared bytes are counted once, even when presented in several logical candidates. Elapsed time measures the full ten-task search, including prefill, cache copies, candidate decode, and verification. A separate random-weight INT8 check exercises 100 prefix comparisons and exact candidate-0 replay with both cache types and both Fast-KV settings.

## Thresholds

- At least four seeds must show a decoded-byte ratio ≤ 0.75 and at least four must show a wall-clock ratio ≤ 0.80. For each ratio, both snapshot types must meet the threshold on the counted seed.
- All five seeds and both snapshots must have no accuracy drop, and all candidate-0 comparisons must be exact. Score per task and retain each seed's measurements.
- Engineering requires bare offline pytest with zero failures, skips or warnings, standalone dense and boundary prefix probes at 0.0, 100 branch-specific comparisons at 0.0, exact INT8 repack and replay, zero donor forwards, and controlled flag-off parity against Phase 65 and v3.15.0. Normalize variable timing and commit metadata in comparison checkouts.

The source, this protocol, the runner and regression tests are frozen in a single commit before scoring. The runner records commit, tree, protocol and runner hashes before it evaluates either arm. Supply clean parent and release checkouts with `--parent` and `--release`, a new external `--out` path, and set `PYTHONHASHSEED=0`.

## CLI

Use `--entropy-branching --candidates 8` with `search-verified` or `eval-ladder` to activate the opt-in path. Set `--branch-entropy-threshold` to a value in [0, 8] bits and use `--no-branch-boundary-only` to permit forks at every position. Only the first qualifying point forks. When no point qualifies, identical logical candidates share a single physical continuation. Staged search policies apply sharing within each wave and retain their verification and escalation decisions.
