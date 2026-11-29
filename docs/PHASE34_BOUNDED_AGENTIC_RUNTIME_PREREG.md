# Phase 34 bounded agentic runtime CPU preregistration

Base is annotated v2.10.0 at `3f66907608a5d17cef8569de8ac1152916f867e9`.
Commit this protocol, code, fixtures and tests as one direct child before
scoring. Run from the clean frozen source with
`python benchmarks/phase34_bounded_agentic_runtime.py --out /absolute/external/phase34.json`.
Use one CPU thread and deterministic algorithms. Publish all five outcomes,
including failed criteria, in a follow-up commit.

## Frozen offline checks

- Use seeds 4501 through 4505. Create a seed-matched width-32, 32-byte-context
  native archive and export it as INT8. Check exact native INT8 state and
  round-trip probability parity.
- Per seed reject six path probes across read, write and Python-script tools
  for parent traversal and absolute paths. Check that the sentinel outside
  the working directory keeps its original bytes. Require that the bounded
  Python language rejects a socket import. Require the looping Python
  program to stop at the hard 0.15-second tool deadline.
- For each archive replay the same seeded workspace script twice on fresh
  directories and once from a cold INT8 re-export. Require equality of
  complete JSON reports. Do the same for one real model-proposed action turn.
  Native output quality is outside this engineering comparison.
- Give the deterministic scripted policy the fixed terminal sum problem and
  160-page text approval-reference task. The terminal policy lists, reads,
  executes arithmetic, reads the final file and finishes. Grading asserts
  the output bytes and retained source in read-only subprocesses. The text
  policy reads the retrieved approval passage and finishes with the reference
  from the fixture. Require 1/1 pass@1 in both Tier 3 suites per seed. A
  separate five-call repeated-list script must trigger termination before
  its third identical execution with `--self-monitor`.
- Run one mixed pack per seed through the actual `eval-ladder` CLI with two
  native candidates for each single-turn fixture and the explicit scripted
  Tier 3 policy. Use the Phase 30 fixture rows with four output bytes per task.
  Require all three tiers to have rows, and verify every ledger row's exact
  Git, snapshot, task-pack and policy SHA pins. Run 20 paired native prefix
  probes per seed, using two different suffixes against the isolated prefix.
  Require exactly `0.0` maximum difference and zero donor forwards.
- Require byte-identical Tier 1/2 library reports against v2.10.0 on the
  same archive and pack. Run bare offline `pytest -q` for engineering.

## Agent and evaluation contracts

```sh
python -m nexus_expanse.cli agent-run --snapshot model.pt \
  --task 'Read input.txt and save a summary to summary.txt.' --workdir ./workspace \
  --max-steps 8 --candidates 4 --always-wake --no-episodic --self-monitor
python -m nexus_expanse.cli eval-ladder --snapshot model.pt --tasks-jsonl tasks.jsonl \
  --self-monitor --ledger-jsonl ledger.jsonl
```

The agent sends the task, a short optional note and at most two observations
in a maximum 6,144-byte prompt. Each turn verifies one JSON call schema across
bounded candidates and executes one selected action. A new turn can repair
invalid JSON once. The Phase 32 collapse and repetition signals can end the
run, as can three repeated identical actions. Every tool gets a hard worker
deadline. Native proposal generation has a fixed decoded-byte and candidate
budget per turn.

The tool runtime uses POSIX directory descriptors and no-follow opens.
Workspace paths must be relative, intermediate directories must already
exist, and file tools require ordinary files without hard-link aliases.
Writes replace through a same-directory staging file. Every filesystem call
runs in an isolated subprocess with resource limits and an empty environment.
The worker interprets a bounded Python subset over plain data and explicit
workspace capabilities. It supports assignments, arithmetic, lists, loops,
assertions, and selected string operations. There is no native execution of
candidate code, import, socket, free-form attribute access or host process
capability. An unsupported platform fails closed for filesystem operations.

Terminal JSONL rows supply `suite: terminal_sandbox`, `id`, `prompt`,
`files` mapping relative paths to UTF-8 text, and `tests` containing assertion
scripts in the bounded subset. An optional `max_steps` fixes the rollout
budget. Each row starts in a fresh temporary workspace. All assertions must
pass against its final state. The grader source stays outside the agent
workspace. This follows the terminal benchmarks' single-rollout, binary
final-state scoring contract on local compatible fixtures. The official
container harnesses, task datasets and their broader command surface are
outside this adapter. [Terminal-Bench runner](https://www.tbench.ai/run)
· [Terminal-Bench-Science 0.1](https://www.tbench.ai/news/terminal-bench-science-0-1)

Long-document rows use `suite: long_doc_qa`, `id`, `prompt`, `document` with
pre-extracted UTF-8 text, and `answer` with the exact short reference.
Deterministic lexical retrieval suggests four overlapping chunks over a
maximum 128 KiB text workspace. The agent reads those chunks or other
available chunks using bounded tool calls. The final answer is compared
under the existing short-answer normalization. Public GDP.pdf uses
criterion rubrics. Exact-answer scoring here is the requested local
deterministic contract. [GDP.pdf methodology](https://artificialanalysis.ai/evaluations/gdp-pdf)

Tier 3 boards expose pass@1 for one rollout per task even when the model
samples multiple action candidates per turn. Scripted qualification is
explicit. `agent-run --script-jsonl` accepts one tool object per line.
`eval-ladder --agent-script-jsonl` accepts one object per Tier 3 row with
`suite`, `id`, and ordered `actions`. Its ledger labels scripted results
and pins the policy content SHA. Tiers 1 and 2 continue to use native model
decoding. The fixture verdict does not measure official benchmark ability.
