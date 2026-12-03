# AGENTS.md — NexusExpanse Engineering, Scientific & Anti-Drift Contract

This document defines the mandatory operating guardrails, custody contracts, and anti-drift rules for all contributors and coding agents working in `spoonman136668-ai/NexusExpanse`.

---

## 1. General AGI & Anti-Drift Guardrails

### 1.1 North Star
NexusExpanse is a **compact, bloat-free, general-purpose raw-byte AGI core** (~139M baseline + bloat-free capacity and memory mechanisms) targeting local consumer GPUs (**RTX 5070 Ti 12 GiB**, BF16 / INT8). It is **never** a dense subword/token model and **never** a math-only specialist. General-purpose capability is a research goal.

### 1.2 Hard 15% Math Byte Cap
Math and formal verification content must **never exceed 15% of total raw UTF-8 training bytes** — measured strictly by **actual UTF-8 bytes** (never row counts) — in any generalist training run, multi-domain corpus build, or architectural qualification gate. Runs violating this cap fail closed before GPU compute is dispatched.

### 1.3 5-Pillar Promotion Rule
No generalist release or architectural feature may be promoted on math accuracy or aggregate perplexity alone. Every generalist gate must score held-out domains **independently** across all five pillars:
1. **World Knowledge & Prose** (`fw128` / `fw192` + held-out prose/science BPB & factual recall)
2. **Multi-Language Code** (held-out code BPB across Python + C/C++/Go/Rust/JS/shell + offline syntax/unit checks)
3. **Non-Math Instruction & Verbal Reasoning** (held-out non-math instruction, summarization & verbal/commonsense reasoning BPB + constraint checks)
4. **Bounded Math & Formal Logic** (strictly within the `<= 15%` training byte cap)
5. **Epistemic Calibration, Abstention & Harbor-Bridge Safety** (`v3.12.0`–`v3.15.0` epistemic memory, abstention, tool data firewall, and Harbor-Bridge zero regression)

**Anti-Drift Failure Rule:** Any candidate arm (including Phase 60 Arm C) **fails** if aggregate held-out BPB improves while held-out **code** BPB or general **prose / non-math instruction** BPB regresses relative to the control arm.

### 1.4 Non-Negotiable Invariants
Every branch, training harness, inference path, and exported artifact must uphold all of the following:
- **100% Raw UTF-8 Bytes (`0..255`), Zero Tokenizer:** All models operate directly over byte IDs `0..255` with no BPE, SentencePiece, or external vocabulary tables.
- **Zero Donor Execution:** `donor_forward_calls == 0` across all training, assimilation, evaluation, and verification receipts.
- **Strict Prefix Causality:** Exact `0.0` maximum logit discrepancy across 100 probes (`python benchmarks/prefix_causality_dev.py`).
- **Bit-Exact INT8 Snapshot Replay:** Deterministic restore and exact INT8 repack parity across `verify`, `generate`, `Fast-KV` (`--fast-kv-cache`), and `--specialist-bank` routing; omitted/flag-off paths must retain byte-for-byte parity with the baseline release.
- **Zero Forgetting:** `<= +0.01 BPB` anchor drift on held-out `fw128` relative to the warm-start base snapshot.
- **Modular `L09 -> L10` Boundary:** Preserve the clean split boundary between lower representation layers (`L01–L09`) and upper reasoning/readout layers (`L10–L15` + LM head) with **no hardcoded single-specialist-per-prompt ceiling**.
- **Zero Mind-Palace Runtime Coupling:** NexusExpanse runtime, CLI, training, and evaluation modules must remain completely self-contained with zero runtime imports, shared state, or hidden hooks into external orchestration. Mind-Palace is an optional external add-on.
- **Post-export cleanup:** Immediately after the exported INT8 `.pt` passes `verify`, delete the completed run’s owned `*_run/` directory and stem cache. Keep the verified export, its SHA-256 manifest, and the immutable receipt outside those paths.
- **Implementation Guardrails:**
  - Always call `.copy()` on packed/read-only NumPy byte buffers before converting to PyTorch tensors (`torch.from_numpy(...)`).
  - Always use `float32` (never `float16`) for CPU fallback paths when CUDA autocast is disabled.
- **Local-First Execution & Provenance:** Execute live gates locally on the RTX 5070 Ti with cryptographic **SHA-256 artifact manifests**, external artifacts stored outside the git checkout (`../nexus_out/`), and separate **ENGINEERING**, **SCIENTIFIC**, and **DEPLOYMENT** verdicts in every report.

---

## 2. Mandatory 5-Point Pre-Phase Anti-Drift Checklist

Before creating a phase branch or dispatching GPU compute, verify and record all five checks:

1. **Generalist Alignment Check:** Confirm `<= 15%` math byte share (by raw UTF-8 bytes) and verify that world knowledge/prose, multi-language code, and non-math instruction/verbal reasoning are each scored independently.
2. **Bloat & Hardware Check:** Confirm strict raw-byte `0..255` operation, RTX 5070 Ti (12 GiB) BF16/INT8 VRAM compatibility, and no hardcoded single-specialist routing ceilings or dense parameter bloat.
3. **Baseline & Regression Protection:** Confirm `fw128` / `fw192` anchor baselines, `1,172+` offline `pytest` checks, `0.0` prefix causality across 100 probes, and zero regression on `v3.12.0`–`v3.14.0` epistemic memory, abstention, tool data firewall, and `v3.15.0` Harbor-Bridge suites.
4. **Preregistered Gate Discipline:** Lock arms, corpus SHA-256s, evaluation metrics, seed count (5 seeds for qualification gates), and exact pass/fail thresholds in a committed preregistration document **before** running scored compute.
5. **Local Execution & Provenance:** Bind git commit SHA, corpus/snapshot SHA-256 manifests, and immutable evidence receipts; report **ENGINEERING**, **SCIENTIFIC**, and **DEPLOYMENT** verdicts separately.

---

## 3. Repository Custody, Isolation & Reporting Rules

- **Immutable Evidence & Audit Branches:** Never overwrite prior `evidence/*.json` files, winning specialist banks under `../nexus_out/`, or protected/audit `dev/*` branches. Preserve negative and mixed results unchanged.
- **Worktree Isolation:** Run concurrent phases and docs-only syncs in clean, isolated git worktrees so active training/audit checkouts and `../nexus_out/` artifacts are never disturbed.
- **Zero Reference Peeking & Leakage Firewall:** All train/eval/anchor streams must verify exact `0` shared 32-byte windows against each other and against excluded benchmark packs (`eval_ladder_pack.jsonl`, `livebench_official.jsonl`).
- **Release Discipline:** Never merge to `main` or tag a release without explicit owner approval after all preregistered engineering and scientific gates pass.
- **Verified Milestone Baseline:** The runtime baseline is annotated tag `v3.15.0` (`cfd3308d988a2901ef4f95a454d0f6ab42f8439c`), incorporating verified milestones `v3.12.0` (Phase 54 WSD+EMA), `v3.13.0` (Phase 55 Epistemic Memory), `v3.14.0` (Phase 56 Abstention & Tool Data Firewall), and `v3.15.0` (Phase 57 Bounded Harbor Bridge). See `ROADMAP.md` for post-`v3.15.0` phase numbering and active audit branches.
