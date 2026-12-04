# Phase 67 differential attention development results

Frozen source: `2ba18bc34f0a54c1b8506dac32d2366f42c8f4e6`. Base: `54c243dfbffe9a9f3efff72e38706d9640ffb7b0`.

ENGINEERING: **PASS** (1186 tests; zero failures, skips or warnings).
SCIENTIFIC/GATE: **FAIL**. DEPLOYMENT: **NOT_PROMOTED**.

[Full immutable receipt](../evidence/phase67-diff-attention-dev-001.json) · [Preregistration](PHASE67_DIFF_ATTENTION_PREREG.md) · [Offline test log](../evidence/phase67-diff-attention-pytest.txt)

Arm A is Phase 65 boundary compute. Arm B enables differential attention only on the upper boundary layers. Both use four layers, dim64, four heads, the same original projections and KV shapes. All shared starting weights match. Parameter overhead: 0.1687% (192 parameters). KV bytes/shapes match exactly on all five seeds.

| Seed | Step-time B/A | Equal-step aggregate BPB delta | Equal-step protected win | Equal-wall aggregate BPB delta | Equal-wall protected win |
| --- | ---: | ---: | :---: | ---: | :---: |
| 7901 | 1.1316 | -0.020412 | True | +0.141360 | False |
| 7902 | 1.1671 | +0.016071 | False | +0.241603 | False |
| 7903 | 1.2483 | +0.018821 | False | +0.300726 | False |
| 7904 | 1.1571 | -0.043561 | True | +0.257279 | False |
| 7905 | 1.2302 | +0.021778 | False | +0.346764 | False |

Qualified equal-step wins: **2/5**; equal-wall wins: **0/5**; speed <=1.10x: **0/5**. Each requires at least 4/5. Protected wins require zero regression on prose, code and instruction. Negative BPB deltas favor B.

Mean step-time ratio: **1.1869x**. Mean aggregate BPB deltas: equal steps **-0.001461**, equal wall **+0.257546**.

| Arm | Maximum upper context magnitude | Maximum projected magnitude | Context/projected outlier ratios | Mean FP32/INT8 logit MAE | Mean MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| A control | 5.969344 | 18.315907 | 0.00000000 / 0.00000000 | 0.03393780 | 0.00187833 |
| B differential | 1.336602 | 3.061706 | 0.00000000 / 0.00000000 | 0.03327357 | 0.00183976 |

Outliers use abs(x)>6 times per-vector RMS; see the frozen protocol for sites and epsilon. These are descriptive synthetic CPU metrics, not evidence of production INT8 quality or GPU speed.

All 100 legacy, 100 boundary flag-off and 100 differential prefix probes had exactly 0.0 discrepancy. Raw FP32 and INT8 prefill/standard/Fast-KV logits, INT8 repacks and live cursor continuation were exact, including byte-history eviction. Donor forwards: 0. Explicit flag-off boundary snapshots/logits/training matched Phase 65; default CLI/snapshot/training parity matched v3.15.0.

The first five-seed outcome is preserved. No outcome-driven tuning, seed substitution or timing reruns were used. Tests bind the frozen source; the publication commit changes only evidence/documentation. Main, tags and other audit branches remain outside this change.
