# NexusExpanse — THINGS AND SUCH continuation handoff

## Status and provenance

This is a repository-grounded recovery handoff for the Codex session titled **THINGS AND SUCH**, not a transcript-derived record. The originating conversation, unpushed changes, local artifacts and owner GPU results were unavailable when this file was prepared. Do not infer chat-specific instructions or claim that the chat's work is finished. If the original session is accessible, recover its exact remaining tasks and reconcile them with this document before proceeding. Ask for the transcript only when a specific missing decision cannot be recovered from repository or local evidence.

- Repository: `spoonman136668-ai/NexusExpanse`
- Main observed at: `6add32128306c4bfed0f84473e002e57605a5d7b` (Handle nested corpus shares and batch five-pillar byte scoring).
- Verified release baseline per AGENTS.md: `v3.15.0`, commit `cfd3308d988a2901ef4f95a454d0f6ab42f8439c`.
- This document is a docs-only handoff, not a release, qualification receipt or authorization to merge.

## Mission

Resume unfinished work without restarting NexusExpanse. Preserve its compact, general-purpose raw-byte research direction and advance the actual owner-defined objective. Finish verifiable engineering work and explicitly separate it from open scientific and deployment qualification. General-purpose AGI is a research goal, not an established capability.

## Mandatory read order

1. `AGENTS.md` (binding engineering, scientific, anti-drift and custody contract).
2. `ROADMAP.md` (baseline and phase registry; cross-check against newer remote branches).
3. `README.md`, particularly five-pillar scoring.
4. `docs/PHASE64_FIVE_PILLAR_EVAL_PREREG.md` and `evidence/phase64-five-pillar-eval-dev-001.json`.
5. Relevant branch-specific preregistrations, immutable receipts, `docs/RESEARCH.md` and `docs/LIVE_COLAB_RECEIPTS.md`.
6. Inspect `nexus_expanse/cli.py`, `nexus_expanse/five_pillar_eval.py`, `nexus_expanse/perplexity.py`, `tests/test_phase64_five_pillar_eval.py` and associated benchmarks when recovering the evaluation work.

## Verified repository observations and limitations

- Main's recent history includes Phase 64 five-pillar decision verification (`42599395701570420f466f4756c1361ae1414d16`), frozen decision and replay receipt (`3f1f758d35185b30c88500ef4a81d8fbc41ea468`), and later nested corpus shares/batched byte scoring (`6add32128306c4bfed0f84473e002e57605a5d7b`).
- The frozen Phase 64 receipt is bound to the earlier source commit, not the latest main. It documents synthetic CPU development decision/replay testing, not real-model five-pillar scientific qualification. Fixture self-comparison and safety checks do not establish useful generalist ability.
- The newer scoring path supports reference and chunked BPB, with matching protocol, precision, context and inputs required for comparisons. Chunked mode uses independent causal windows and resets positions; do not silently compare against the reference scorer or claim equivalence to full-stream context.
- The roadmap records Phase 60 frozen CPU parity tolerance misses and an open RTX qualification; Phase 61 frozen CPU recall passed 0/5 seeds. Preserve these outcomes.
- Remote research branches extend beyond the roadmap's Phase 58–61 listing (including Phase 71 narrow byte stem, 72 GRPO/CAdamW, 73 soft MTP, 74 VRES/Goldilocks, 75 nullspace surgery). Their existence does not imply acceptance or establish which one THINGS AND SUCH was working on. Enumerate all remote branches and read their receipts before allocating a new phase or combining work.
- No live tests, GPU runs or local artifact checks were performed during creation of this handoff.

## First actions

1. Run `git status --short --branch`, `git worktree list`, `git remote -v`, `git fetch origin`, `git branch -avv` and inspect recent log and diffs. Preserve dirty/untracked changes; never reset, clean, force-push or overwrite another active checkout. Record local HEAD and remote SHA.
2. Recover the exact originating task from existing local work, branch history, logs, preregistrations and owner-supplied chat context. Build a task ledger with requirement, source, status, evidence, blocker and next action. Do not substitute a new unrelated phase for the missing chat goal.
3. Inspect external `../nexus_out/` artifacts read-only, including snapshot/manifest digests and run receipts, if available. Do not copy private paths, credentials, corpora or large artifacts into this public repository.
4. Select the existing relevant branch or an isolated new worktree/branch from the correct verified base; do not modify frozen audit branches. Reconcile phase numbers with the complete remote registry. This handoff branch is not a research baseline.
5. Establish a reproducible baseline and targeted regression tests before code changes. For current Phase 64 scoring work, inspect coverage of nested manifest shares, malformed/missing overlap and anchor evidence, causal window boundaries, padding, routing prefix, dtype and protocol mismatch. Treat these as proposed verification checks, not confirmed defects.
6. Execute the recovered outstanding work, using the smallest correct changes. Test the root cause, run targeted tests then the full applicable offline suite, verify snapshot replay and prefix causality, and retain exact commands/results. Do not stop at a plan if implementation is feasible.

## Non-negotiable rules (AGENTS.md controls)

- Native byte IDs 0–255; no tokenizer or dense parameter bloat; approximately 139M baseline with bloat-free capacity mechanisms.
- Zero donor execution; exact 0.0 max prefix discrepancy across 100 probes; bit-exact INT8 repack/replay; flag-off parity; fw128 anchor drift at most +0.01 BPB.
- Preserve L09→L10 split, compositional routing without hardcoded one-specialist ceilings, and zero Mind-Palace runtime coupling.
- Math/formal verification at most 15% by actual UTF-8 training bytes. Verify zero shared 32-byte windows across protected train/eval/anchor/exclusion streams; reported manifest counts are not independent proof.
- Score all five pillars independently: world knowledge/prose, multilingual code, non-math instruction/verbal reasoning, bounded math/formal logic, and epistemic calibration/abstention/Harbor-Bridge safety. Reject masked code/prose/instruction regressions and math-only promotion.
- Before scored GPU compute, commit preregistration with arms, corpus SHA-256, metrics, five seeds, thresholds and anti-drift checklist; local-first RTX 5070 Ti target with the repo's 12 GiB budget. Confirm actual device availability and limits; never fabricate GPU receipts or change thresholds after seeing results.
- Respect CPU FP32 fallback and copy read-only packed NumPy buffers before torch conversion.
- Keep artifacts external, preserve immutable evidence and negative outcomes, and follow post-export cleanup only for the completed run's owned directories after INT8 verification and preservation of export/digest/receipt.
- Never merge to main or tag a release without explicit owner approval after required gates pass.

## Verification starting points

From the appropriate clean worktree with repository dependencies installed:
```sh
python -m pytest tests/test_phase64_five_pillar_eval.py
python -m pytest
python benchmarks/prefix_causality_dev.py
python -m nexus_expanse.cli eval-pillars --help
```
Use the preregistration's frozen gate command with a clean v3.15.0 checkout and a new external output path where applicable. Verify actual CLI options and environment before running. Bind all new receipts to the exact commit/tree, corpus/snapshot SHA-256, protocol and tool versions. Do not overwrite frozen evidence. If required local GPU, snapshots or corpora are absent, complete feasible offline checks and report precisely which qualification remains blocked.

## Completion criteria

- Exact THINGS AND SUCH scope is recovered and every confirmed outstanding task is implemented or explicitly blocked with evidence.
- Existing working behavior and mandatory invariants are preserved; applicable targeted and full offline tests have recorded results.
- Required scientific gates are actually executed on preregistered inputs, or clearly marked unqualified; no synthetic evidence is presented as production capability.
- Report separate ENGINEERING, SCIENTIFIC and DEPLOYMENT verdicts; include branch/commit, changed files, test commands/results, immutable receipt paths and SHA-256s, unresolved issues and next owner action.
- Update a continuation ledger with actual progress so another Codex session can resume without repeating work. Do not claim release, merge or full completion while scope or required evidence remains missing.
