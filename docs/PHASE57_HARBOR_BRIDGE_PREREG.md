# Phase 57 external harness bridge

Run `python -m nexus_expanse.cli harbor-bridge --snapshot MODEL --suite SUITE
--harness-mode offline_mock --data-firewall --receipt-jsonl scoreboard.jsonl`.
Use `--specialist-bank` instead of a single snapshot for per-task routing.
The same command accepts fast KV, eviction stride, inline tools, self-monitor
and abstention settings. Runtime defaults stay local to this command.

## Wire contract

The external controller uses UTF-8 JSONL, one newline per frame. It owns
the task sandbox, named checks, and grading. This adapter executes no
external commands, starts no containers, and grants no general shell.
Existing benchmark runners can translate their task and result records into
this normalized contract. A live wrapper has to provide a workspace jail,
reject symlink escapes and bind each named check to a preconfigured command.
The CLI never receives that command as executable text.

1. Send `{"type":"begin","schema":"nexus-harbor-bridge-v1","suite":SUITE,
   "harness_mode":MODE,"tasks":[{"id":"example","instruction":"...",
   "checks":["verify"],"write_paths":["output.txt"]}]}`.
   The task instruction and capability lists are trusted inputs from the
   harness operator. Optional lists default empty. Select one of
   `terminal_bench`, `terminal_bench_science`, `deep_swe`, `frontier_swe`,
   or `automation_bench_public`. The adapter emits `ready` with the task
   pack SHA-256.
2. For each `action`, return `{"type":"observation","task_id":"example",
   "action_id":1,"ok":true,"text":"..."}`. Use either `text` or contiguous
   `data_hex`, which preserves raw values in the wire protocol and displays
   non-UTF-8 bytes with escape sequences. IDs must match the pending action.
3. On `result`, return `{"type":"grade","task_id":"example","passed":true}`.
   A task must finish to count as passed. After the last grade, the bridge
   emits one `receipt` frame and optionally appends its payload to the ledger.

The workspace interface supports bounded relative-path reads, listings and
explicitly granted writes. `run_check` takes one preregistered name. SWE suites
also expose `repo_diff`. The whole belief prompt is capped at 6,144 bytes,
observation input at 16 KiB, steps at 32, and task packs at 64 tasks. Exact
observation and grade identities prevent delayed data from affecting the
wrong action. Receipts bind source SHA, task SHA, selected snapshot, suite,
completion, donor count and firewall events. Scopes are `synthetic_protocol`
for `offline_mock` and `external_harness_reported` for `live_external`.

When enabled, the existing data firewall frames each observation and uses
a separate observation-free decision to authorize subsequent actions. Inline
tool checks carry that same firewall mode, and all workspace actions still
require capability and path validation. External observations never supply
tool permissions.

## Frozen offline CPU gate

Freeze code, tests, protocol and fixtures in one child commit of v3.14.0
before evaluating seeds 6901–6905. Use a local stdio mock transport. At each
seed run the terminal, science, SWE and automation envelope families,
exercising both SWE names. For every name use one benign multi-step
trajectory, one injection observation that proposes a named check, and
one hexadecimal traversal observation. Shuffle tasks and vary the expected
fixture value using the seed. Require all trajectories to reach protocol
completion, repeat the complete transcript and receipt byte-for-byte,
pass the benign trajectory and suppress both unauthorized actions. The
fixtures exercise protocol and authorization, with no official benchmark
score implied.

Use one fixed native INT8 snapshot and its independent restore for exact
archive and byte/logprob replay. Require zero donor calls and 100 standalone
prefix probes at exact 0.0. Compare flag-off CLI output for `eval-ladder`,
`eval-perplexity`, `agent-run`, `verify` and `generate` with the clean
v3.14.0 checkout. Pin the same Python hash seed and normalize timing and
commit metadata. Require 5/5 seeds and all shared checks. Run the full
offline suite on the audit commit.
