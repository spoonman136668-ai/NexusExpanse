# ROADMAP.md — NexusExpanse Post-`v3.15.0` Generalist AGI Execution Roadmap

This roadmap tracks verified releases (`v3.12.0`–`v3.15.0`), active unmerged `v3.16` audit branches, and the post-`v3.15.0` execution plan governed by the General AGI & Anti-Drift Guardrails in `AGENTS.md`. Historical Gate 1–v0.9 CPU research notes remain preserved in `docs/RESEARCH.md`, and owner GPU receipts remain in `docs/LIVE_COLAB_RECEIPTS.md`.

---

## Verified Release Baseline (`v3.12.0` – `v3.15.0`)

All releases below are frozen, tagged, and verified with `donor_forward_calls == 0`, `0.0` prefix causality across 100 probes, bit-exact INT8 snapshot replay, and zero Mind-Palace runtime coupling:

| Tag | Commit | Verified Milestone | Protocol |
| :--- | :--- | :--- | :--- |
| **`v3.12.0`** | `d278f33` | Phase 54 WSD LR Schedule & EMA | `docs/PHASE54_WSD_EMA_PREREG.md` |
| **`v3.13.0`** | `575efb7` | Phase 55 Epistemic Memory | `docs/PHASE55_EPISTEMIC_MEMORY_PREREG.md` |
| **`v3.14.0`** | `98906d7` | Phase 56 Abstention & Tool Data Firewall | `docs/PHASE56_ABSTENTION_AND_DATA_FIREWALL_PREREG.md` |
| **`v3.15.0`** | `cfd3308d` | Phase 57 Bounded Harbor Harness Bridge | `docs/PHASE57_HARBOR_BRIDGE_PREREG.md` |

### Active Unmerged `v3.16` Audit Branches (Phase Slot Registry)

To prevent phase numbering collisions, the following unmerged audit branches already hold Phase 58–61 slots off `v3.15.0` (`cfd3308d`):

- **Phase 58** — `origin/dev/v3.16-phase58-depth-growth` (`7b8107c`): depth growth (`Keep scratch depth parser contract and infer grown depth`).
- **Phase 59** — `origin/dev/v3.16-phase59-top-loss-and-fused-adamw` (`fe9ce3e`): top-loss & fused AdamW (`Record frozen Phase 59 CPU gate results`).
- **Phase 60** — `origin/dev/v3.16-phase60-cssb-byterho` (**`08ce2fc7`**): **`CS-SB + Byte-Rho`** (`Record Phase 60 frozen CPU results and codec tolerance misses`). **Phase 60 already holds the `CS-SB + Byte-Rho` slot with zero numbering collision.**
- **Phase 61** — `origin/dev/v3.16-phase61-uttt-chunk-memory` (`acd8206`): Universal Chunk-Wise Shared Fast Weights (`uTTT`) (`Record Phase 61 null recall result and compose the VICReg training hook`).

---

## Stage 1 — Phase 60: `CS-SB` + `Byte-Rho` (Cached-Stem Split-Backprop + Excess-Surprisal Byte Filtering)

- **Audit Branch:** `dev/v3.16-phase60-cssb-byterho` (frozen CPU audit at `08ce2fc7`; CPU engineering missed its parity tolerances, and RTX 5070 Ti qualification remains open).
- **Cached-Stem Split-Backprop (`--cache-stem-layers 9`):**
  - Deterministically freeze lower representation layers `L01–L09` (byte/position embeddings + first 9 blocks) and cache `h_09` activations + base reference losses in capped rolling shards under `nexus_out/stem_cache/` with cryptographic SHA-256 manifests and cleanup of the completed run directory and stem cache immediately after the exported INT8 snapshot passes `verify`.
  - Train upper layers `L10–L15` + untied LM head with **AdamW + WSD + EMA**, then re-stitch the exact frozen stem with trained upper weights on INT8 snapshot export (verifying exact `0.0` frozen-weight diff and exact INT8 repack).
- **Excess-Surprisal Byte Filtering (`--byte-rho-topk 0.30 --byte-rho-anchor 0.05`):**
  - Rank valid byte positions by excess surprisal (`current_loss - base_reference_loss`) against the generalist `v3.15.0` base model, selecting top `30%` plus a seeded `5%` inverse-inclusion-weighted anchor sample from the complement to preserve general byte distributions.
- **4-Domain Local RTX 5070 Ti Gate Mix (Zero-Overlap, 0 Shared 32-Byte Windows):**
  - **~40%** FineWeb-Edu (world knowledge / prose / science)
  - **~25%** Multi-language code (Python + C/C++/Go/Rust/JS/shell)
  - **~20%** General non-math instruction, summarization & verbal/commonsense reasoning
  - **`<= 15%`** Math & formal verification (**hard cap by raw UTF-8 bytes**)
- **Preregistered 5-Seed Qualification Gate (Arms A: full, B: cached stem, C: B + Byte-Rho):**
  - Arm C reaches Arm A final held-out BPB in **`<= 0.45x`** total GPU wall-clock (`>= 4/5` seeds).
  - Arm C strictly beats Arm A at equal wall-clock (`>= 4/5` seeds).
  - **Zero per-domain regression** on held-out **code** or general **prose / non-math instruction** BPB (Arm C fails if aggregate BPB improves while code or prose/instruction BPB regresses).
  - Anchor forgetting strictly **`<= +0.01 BPB`** drift on `fw128`, plus `0.0` prefix causality, `donor_forward_calls == 0`, and no greedy ladder regression.

---

## Stage 2 — Generalist Multi-Domain Corpus & Ladder Progression (Anti-Drift Checkpoint)

- **Curated Byte-Scale Target:** **30B–50B curated raw UTF-8 bytes** across multi-stage training runs, enforcing exact `0` shared 32-byte windows between train, per-domain eval, anchor (`fw128`/`fw192`), and benchmark exclusion sets, with a strict **`<= 15%` math byte hard cap**.
- **Target Generalist Domain Mix (by raw UTF-8 bytes):**
  - **35%** World Knowledge, Prose & Science
  - **25%** Multi-Language Code & Systems (Python, C/C++, Go, Rust, JS/TS, shell)
  - **20%** General Non-Math Instruction, Tool Use & Verbal/Commonsense Reasoning
  - **`<= 15%`** Math & Formal Verification (**hard cap**)
  - **5%** Epistemic Calibration, Abstention & Firewall Safety
- **5-Pillar Multi-Domain Eval Ladder (Required Before Promotion):**
  1. **General Language & World Knowledge:** Held-out `fw128` / `fw192` prose & science BPB + factual recall.
  2. **Code Comprehension & Generation:** Held-out multi-language code BPB + offline syntax and bounded unit-test verification.
  3. **Non-Math Reasoning & Instruction Following:** Held-out non-math instruction/reasoning BPB + constraint compliance checks.
  4. **Bounded Math & Formal Logic:** Held-out math BPB + bounded symbolic/tool-native verification within the `<= 15%` corpus cap.
  5. **Epistemic Memory, Abstention & Harbor-Bridge Security:** Zero regression across `v3.12.0`–`v3.15.0` epistemic memory, abstention, tool data firewall, and Harbor-Bridge suites.

---

## Stage 3 — Phase 61: Universal Chunk-Wise Shared Fast Weights (`uTTT`)

- **Audit Branch:** `dev/v3.16-phase61-uttt-chunk-memory` (`acd8206`). The frozen CPU recall gate passed 0/5 seeds.
- **Design & Opt-In Contract:**
  - Opt-in chunk-wise shared fast weights via `--uttt-chunk-size`, `--uttt-dim`, and `--uttt-layers`.
  - Flag-off (`0`) preserves byte-for-byte parity with `v3.15.0`.
- **Mandatory Invariants:**
  - Strict chunk causality (**`0.0`** prefix causality across 100 probes).
  - **`O(1)`** fast-weight memory footprint scaling cleanly through **4,096+ raw bytes** of context.
  - Full compatibility with `Fast-KV` (`--fast-kv-cache`), bit-exact INT8 snapshot replay, and deterministic context resets between independent prompts/sessions.

---

## Stage 4 — Phase 62+ R&D Backlog (Bloat-Free Capacity & Working Memory)

Future post-Phase-61 research tracks prioritized for bloat-free generalist capability on consumer GPUs:

1. **Causal Delimiter-Gated Fast-Weight Memory (`CD-FWM`) & Decoupled Context Windows:** Selective delimiter-triggered working-memory updates coupled cleanly across the `L09 -> L10` boundary and `Fast-KV` eviction windows.
2. **Two-Lane Consolidation + Paged Orthogonal Modules:** Separate plastic working updates from consolidated long-term weights while explicitly guarding against the **Orthogonality Dilemma** — ensuring strict subspace orthogonality never degrades cross-domain transfer or compositional generalization across prose, code, and reasoning.
3. **Deep-Layer `L10–L14` RAM/NVMe Prefetching:** Asynchronously prefetch upper-stack expert/module weights from host RAM/NVMe hidden behind the frozen `L01–L09` stem compute window, scaling effective generalist capacity without inflating active RTX 5070 Ti 12 GiB VRAM.
4. **Native Byte Self-Speculative Decoding:** Test byte-level draft and verification paths while preserving deterministic decode behavior and prefix causality.
5. **Looped-Core / Predictive-State Extensions & Modular Multi-Specialist Routing:** Recurrent latent depth / predictive-state refinement and compositional multi-specialist routing across the `L09 -> L10` boundary without hardcoded single-specialist-per-prompt ceilings or dense parameter bloat.
