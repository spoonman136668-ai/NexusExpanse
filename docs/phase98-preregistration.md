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
