# Phase 121 — ZPD falsification protocol

Standalone CPU pilot; SCIENTIFIC UNVERIFIED; no deployment. This is a local
pre-run protocol, not a committed production preregistration. No GPU dispatch.

Frozen pilot: seeds 11, 23, 37, 53, 71; 120 AdamW steps, batch 24, lr 0.003,
identical byte classifier and initialization per seed. Uniform levels 1–8,
fixed schedule 1–8, adaptive EMA 1–8; held-out levels 9–10, 32 unique tasks
per domain/level; no feedback from holdout. Shared independent random streams
for task content, scheduler and evaluation. Score exact one-byte pass@1,
macro-averaged over domains and levels, at steps 0, 40, 80, 120. Compare
trapezoidal learning-curve AUC (normalized by steps), steps, episodes and bytes.
CPU pilot gate (not a pytest assertion): adaptive final mean >= strongest
control +0.05 absolute and adaptive AUC >= strongest control +0.03; adaptive
final >= both controls in at least 4/5 paired seeds. No post-result tuning.
Check both <=15% restricted episode and raw-byte shares at every admission;
charge arithmetic, formal deduction, bracket and JSON validation. Count bytes
of prompt + answer + two newline separators. Exact task identity and shared
32-byte stream-window intersections must be zero between train and holdout.
Report calibrated-frontier admissions / all admissions, not just successes.
Pilot model emits one byte (not full code/text); no claim of production transfer.

Production gate remains UNVERIFIED: on identical pinned pretrained snapshot,
matched optimizer steps, tokenless raw bytes, training byte/forward/compute
budgets and fully trained controls, repeat five seeds with independent
qualification; require above gains and fw128 delta <= +0.01 BPB for every seed,
all five generalist pillars, no code/prose/instruction regression, zero donor
calls, 100 exact prefix probes, INT8 replay, full final regression, actual
excluded benchmark/corpus 32-byte leakage firewall and SHA-256 manifests.
Freeze external holdout/corpus/snapshot hashes and commit protocol before
production scored compute. Stop on missing custody, cap/leakage violation or
anchor drift; retain all negative trials. No inference integration or release.

## CPU pilot receipt (appended after scored run)

ENGINEERING PASS (standalone): 6 passed in 13.37 s, Python/PyTorch 2.10.0+cpu,
pytest 9.0.2. Two earlier runs exposed engineering defects (default controller
ceiling mismatch; unhashable bytearray windows); fixed before the complete
comparison, no threshold/model/budget tuning based on scored results.
SCIENTIFIC FAIL for pilot hypothesis; production SCIENTIFIC UNVERIFIED.
DEPLOYMENT not performed. No donor model or donor call path exists in pilot.

| Seed | Uniform final % | Fixed final % | Adaptive final % | Adaptive frontier % |
|---|---:|---:|---:|---:|
| 11 | 40.179 | 37.946 | 33.036 | 57.639 |
| 23 | 36.384 | 39.286 | 27.009 | 60.069 |
| 37 | 36.161 | 29.241 | 27.679 | 51.701 |
| 53 | 32.812 | 41.518 | 31.473 | 50.972 |
| 71 | 37.500 | 40.179 | 33.705 | 62.431 |
| Mean | 36.607 | 37.634 | 30.580 | 56.563 |

AUC uniform 0.274330, fixed 0.261458, adaptive 0.217262. Adaptive loses
7.054 percentage points to strongest final control and 5.707 points to
strongest AUC control; wins 0/5. Mean wire bytes per run: 46723.4, 46759.2,
36911.8 respectively (not equal bytes). All 15 arms used 2880 episodes;
max restricted episode share 15.000%, max restricted wire share 13.658%.
Zero exact task or shared 32-byte train/heldout stream windows across arms.
Shared holdout SHA256 fc0eab7dd614db0ddec41c091a7c9ced14f142bb1a51daae7bcb958548c6b924.
Pre-run source SHA256 869dc2c7779553f821c30714680becbcdb4b8242ad35926d0c5f3fdeada171ee;
test SHA256 0c35d41aacb572825c334e663a449f3315946ddddc5f0ff18b8e7370da63f0b0;
pre-run protocol SHA256 6b5d703c9355f53f988b54df5523be3be8767cada447824ce7230f13164fc03d.

Limitations: EMA is noisy and may starve unmeasured levels; measured frontier
occupancy is not true underlying task probability. Strict mode refuses an
unmeasured/infeasible frontier; pilot uses explicit fallback. Level is length,
not guaranteed monotonically harder. Domain mix differs between arms; no
production model, full-byte-generation, fw128, real GPU timing, five-pillar
qualification, INT8 or excluded benchmark checks. Do not promote; diagnose
stale/biased estimates, domain coverage and difficulty calibration in a new
preregistered trial with separate probe budgets, matched bytes and compute.
