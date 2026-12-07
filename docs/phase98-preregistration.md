# Phase 98 SimPO development preregistration

Pre-phase checklist, before branch creation: raw 0..255 byte model, zero donor
execution, no second reference model, <=15% math by actual UTF-8 training bytes;
no inference parameters/KV added. Phase 71 base is
f2be574d721b4e677d3d2fe2eeaa585c3e0ef032. Isolated development only; no protected
ref or prior evidence changes. Prior queue branch finished, pushed, and recorded
at Mind-Palace #415 before this phase starts. Mind-Palace has no runtime role.

Arms: unchanged SFT baseline; SimPO beta=2, gamma=.5, SFT anchor=1.
Five seeds 0..4 for a future real-data qualification. Require frozen SHA-256
train/eval/fw128/fw192 corpus and snapshot manifests before scored compute.
No such artifacts supplied: scientific efficacy and GPU deployment UNVERIFIED.
Five pillars scored separately; no code/prose/instruction regression permitted.
Zero shared 32-byte windows between training, evaluation, anchors, excluded packs.

Engineering gates: response-only normalized FP32 log probabilities; FP32
softplus(gamma-beta*(chosen-rejected)) + chosen SFT anchor; weight=0 returns
original training path exactly; no reference model. Math cap checked before
forward/optimization. fw128 BPB is measured before training and after every
update with the same model. Nonfinite scores or cumulative drift >+.01 trigger
atomic weights/buffers/optimizer/RNG rollback and stop adaptation.
Full pytest with -W error, exact 0.0 on 100 baseline/boundary/narrow causal
probes, existing INT8/Fast-KV/BoundaryKV/legacy replay suites, GPU runner and
immutable CPU receipt required. No release promotion from engineering fixtures.

## Use

`python -m nexus_expanse.cli train --simpo-pairs PAIRS.jsonl --simpo-weight 1
--init-snapshot BASE.pt --simpo-fw128-file HELDOUT_FW128.bin
--simpo-exclude-file EXCLUDED_PACK.bin --directory ../nexus_out/unused_run
--save-snapshot ../nexus_out/simpo.pt --simpo-steps 10 --device cpu --dtype fp32`.
The directory argument is retained by the shared legacy train parser; SimPO
adapts in memory and writes only the verified snapshot. No owned run/cache is created.
Pair rows contain `prompt_hex`, `chosen_hex`, `rejected_hex`, `domain` (prose,
code, instruction, math, safety). No truncation or tokenizer is used. The math
fraction counts both actual prompt-response byte sequences, including prompts.
Use an independently held raw fw128 anchor and pass other evaluation/exclusion
streams through repeated `--simpo-exclude-file`. Export verification covers exact
INT8/snapshot replay. Anchor rollback protects FP32 adaptation; real-data,
post-quantization five-pillar quality still requires separate scientific qualification.

At zero weight the normal `--train-file` / `--corpus-dir` SFT path is unchanged.
No pair corpus, anchor, model copy, or preference forward is loaded on that path.
Only nonzero weight dispatches the explicit bounded preference adaptation path.
The configured beta, gamma and SFT weight apply only to that path.

RTX qualification: `python scripts/qualify_phase98_gpu.py --out ../nexus_out/phase98-gpu.json`.
Use `--device cpu` for development evidence (GPU deployment remains UNVERIFIED).
Use the Phase 71 recorded PyTorch 2.10 runtime. Full tests use warnings as errors.
