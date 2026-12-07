# Phase 130 — preregistration proposal

Status: standalone synthetic engineering screen only; no production scientific gate authorized or run. Repository baseline observed `b87a1942eed25eabe9116aa90f817c9ba5872de4` (dev/prototypes). No model checkpoint used. This draft was written before the local CPU screen; the real gate must be committed and independently frozen before scored compute.

## Local screen (fixed before execution)

Five seeds 13001–13005; matched initialization, training samples, optimizer (Adam, lr 0.04), 240 updates of 256 byte pairs, CPU single thread. Arms CE (0,0), Z (1e-4,0), ZF (1e-4,0.5). Synthetic conditional ASCII bigrams in six labeled regimes, not authentic domain corpora. 9.09% math bytes (both input and target count); independently generated eval samples but shared byte pairs intentionally possible. No 32-byte documents or production leakage claim. Same test also runs a deliberately shift-inflated, offset-only positive control: Z must reduce max absolute logit and INT8 logit MAE by at least 50% versus CE. Quantization is symmetric signed per-tensor logit fake quantization, not deployed INT8 weight codec. Comparison checks finite metrics, not superiority. No tuning on held-out results.

## Production falsification gate (proposal; no dispatch)

Freeze warm-start checkpoint, exact candidate tree, runtime/toolchain, corpus and eval manifests (SHA-256), five seeds above, matched optimizer/batch/order/steps/compute and training byte budget, selection policy, and deployed quantizer before any scored run. Compare all three arms above. Use same BF16 path with FP32 loss and real INT8 export/reload; FP8 separately if supported. Record throughput, memory, saturation, logsumexp, abs-logit max/p99, logit MAE, raw and INT8 BPB, 15 equal-width-bin top-1 ECE (byte-weighted), and per-domain results. Evaluate on unmodified CE in bits per byte, never focal loss. Domains: prose/world knowledge, multilingual code, non-math instructions, verbal/structured reasoning, science, math/formal logic. Count actual UTF-8 training bytes including framing; math <=15%. Freeze disjoint train/eval/anchor sets, verify zero shared 32-byte windows against each other and excluded packs. No external teacher or target leakage.

Proposed minimum effect gates, all required: ZF mean macro-domain BPB <= best of CE and Z minus 0.01; no regression in any domain versus CE or Z on five-seed means; absolute post-INT8 BPB drift at least 10% lower than CE and Z (both macro mean of per-domain absolute drifts); ECE no worse than either by >0.005; max absolute logit and logit MAE at least 10% lower than CE. Require paired ZF advantage over both controls on BPB in all five seeds, report all paired effects and uncertainty; five seeds alone do not establish robust external validity. If control drift is zero, candidate must also be zero and no reduction claim is allowed. Z-only must be compared to CE separately; if Z alone wins, reject focal addition rather than promoting combined loss. Evaluate calibration/abstention and safety suites independently. No arm may exceed warm-start fw128 +0.01 BPB on any seed; also record fw192. Run 100 exact prefix probes, native INT8 repack/replay, flag-off loss+gradient+training checkpoint parity, donor call audit, parameter/KV comparison, full Windows/Linux regressions and matched inference timing (unchanged path, measured variance). No promotion if any required gate fails or is missing. Independent reproduction and explicit acceptance required. Stop on nonfinite values, provenance/leakage violation, budget breach or anchor violation; preserve negatives and all consumed trials. No post-result threshold changes.

## Local screen receipt (2026-12-07)

19 pytest cases passed in 10.11 s, PyTorch 2.10.0+cpu, pytest 9.0.2, Linux CPU. No CUDA/FP8 or native Nexus checkpoint. No donor model instantiated; no production donor audit. Synthetic fixture exact prefix parity in 100 probes; no extra parameters or KV state. Flag-off loss bytes and gradients match the flattened native CE path for FP32/BF16, with/without CPU autocast. Not a native inference timing or export test.

Five-seed macro means (six equally weighted evaluation regimes per seed):

| Arm | BPB | INT8 BPB | Mean abs BPB drift | ECE | Mean domain max abs logit | Logit QDQ MAE |
|---|---:|---:|---:|---:|---:|---:|
| CE | 0.941196 | 0.941996 | 0.003371 | 0.085598 | 28.379146 | 0.055965 |
| Z | 0.942305 | 0.942617 | 0.002733 | 0.085432 | 19.324045 | 0.037852 |
| ZF | 0.968116 | 0.967873 | 0.003250 | 0.119965 | 19.044450 | 0.037555 |

Domain BPB (prose/code/instruction/logic/structured/math): CE 0.911816/0.909538/0.927749/0.928531/0.926048/1.043496; Z 0.912997/0.910722/0.928937/0.929649/0.927240/1.044286; ZF 0.944569/0.945395/0.956773/0.953958/0.960334/1.047668. ZF lost on every seed's macro BPB. Offset positive control: max absolute logit 70.723648 -> 11.502474, QDQ MAE 0.139742 -> 0.022613. These are controlled offset results, not native INT8 performance.

ENGINEERING: standalone PASS. SCIENTIFIC: synthetic combined-objective hypothesis negative; native gate UNVERIFIED, no promotion. DEPLOYMENT: not authorized or attempted. Z alone is a candidate for further bounded study, not a demonstrated generalist improvement. All results retained; no post-result tuning.
