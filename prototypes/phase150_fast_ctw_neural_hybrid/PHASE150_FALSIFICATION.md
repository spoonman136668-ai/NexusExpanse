# Phase 150 / 147B — fast preallocated CTW + neural hybrid

Standalone CPU reference only; no runtime integration. User-reported Phase 147: 39.7% BPB reduction and 443 us/byte, not independently verified or matched. Hypothesis: remove per-node tensor allocations while retaining causal adaptation.

Each node predicts KT `(count[b]+0.5)/(total+128)`. Interior nodes mix stop and split with prior odds 1:1. Split predicts from the next reversed-history child. After observing b, update log stop odds by `log(p_KT(b)/p_split(b))`, then increment counts. Leaves use KT. Unavailable short-history children and missing contexts predict uniform; allocate only on observation, and at capacity missing branches stay uniform. Exact for this capped model, not claimed equivalent to unrestricted CTW or Phase 147. Flatten path weights, initialize one borrowed FP64 256-element buffer with uniform contribution, add only nonzero count contributions. O(depth*256) worst-case; fixed 4096 nodes, depth 6, uint64 counts, uint32 child indices, uint8 active symbols. Memory includes owned state and metadata allowance, not process RSS. FP64 probability arithmetic is intentional; production neural CPU fallback remains FP32. Clone borrowed tensor if retaining it. One instance per stream, not thread-safe.

Arithmetic pool `(1-w)*p_neural+w*p_ctw`; geometric pool normalized `p_neural**(1-w)*p_ctw**w`. Both use expert Hedge log-loss, eta=.05, initial weight .5, log odds bounded [-6,6] for recovery. Predict then observe. Off returns original logits object with no CTW allocation. On returns log probabilities. Neural logits must be prefix-only; caller owns neural model. No model parameters, KV, gradients or donor calls added.

## Frozen standalone protocol (before scored run)
Run `python -m pytest -q -s prototypes/phase150_fast_ctw_neural_hybrid`. CPU one torch thread, seeds 150..154. Train tiny byte bigram embedding (256x256 logits), full-batch AdamW 32 steps lr .1, on disjoint procedural code/log/prose files. Freeze weights; hash training/eval files and weights. This is a deliberately weak trained neural control, not Nexus. Zero math training, no five-pillar coverage. Evaluate identical unseen procedural files in all four arms with fresh state per file, all bytes counted. Repeated structures may share short phrases; not a protected holdout or 32-byte decontamination claim. Report all domains/seeds. No post-result tuning.

Latency: each seed's code/log/prose plus 4096 uniform random bytes, fresh default CTW, 256 warmup bytes then measure each full-vector predict+observe pair with perf_counter_ns, including path allocation and buffer fill; median and p95. Each median <=60 us. Excludes neural inference and hybrid pooling; not end-to-end latency. Record CPU/Python/PyTorch; repeat on target host. Engineering: independent dense recursive reference including cap/startup, 100 exact prefix probes, simplex within 1e-12 (floating-point), flag-off identity, bounded state at saturation, ordering and Hedge, frozen neural weights. Adaptation gate: each hybrid beats neural-only on all five macro BPBs and no regression against CTW-only on any macro BPB; code/prose must not regress against either control on any seed. Failure is a negative, not a test to weaken. No arm selection after results.

## Production falsification — NOT EXECUTED
Before scoring bind exact candidate/original Phase 147 SHA/tree, local runner, trained Nexus snapshot/export hashes, protected independent files per seed 150..154, fw128/fw192 and five-pillar suites, toolchain and deterministic flags. Verify leakage exclusions including shared 32-byte windows, math <=15% actual raw training bytes, original Phase 147 equivalence or label architectural difference. Match order, initial context, resets, budgets and hardware across arms. Require each median CTW predict+update <=60 us, report p95, saturation, memory and end-to-end throughput; each hybrid lower BPB than neural-only 5/5 and no regression vs CTW-only per seed, no code/prose regression, fw128 enabled drift <=+0.01, fw192 and regression/safety checks per AGENTS.md. Exact 100-probe production causality, flag-off parity and INT8 replay. Independent reproduction and full final regression on candidate SHA/platform before acceptance. No deployment, promotion, donor or paid API. Preserve negatives; fresh holdouts for repairs. Match original timing hardware before claiming speedup.

## Executed standalone receipt

CPU AMD EPYC 9V74, PyTorch 2.10.0+cpu, pytest 9.0.2. All 9 tests passed in 8.69 s. Engineering: standalone PASS; production scientific and deployment: UNVERIFIED / NOT RUN. Synthetic train/eval cross-set shared 32-byte windows: 0 (procedural files only, no protected packs checked).

```text
...prefix probes=100 max discrepancy= 0.0
.bounded owned-state bytes= 13733035
...environment Linux-6.18.64-x86_64-with-glibc2.41 3.13.5 2.10.0+cpu
latency seed=150 code median=13.180 p95=17.636 us nodes=1856
latency seed=150 logs median=12.879 p95=17.506 us nodes=1822
latency seed=150 prose median=12.909 p95=16.394 us nodes=1781
latency seed=150 random median=32.979 p95=44.245 us nodes=4096
latency seed=151 code median=12.779 p95=16.965 us nodes=1831
latency seed=151 logs median=12.699 p95=17.455 us nodes=1797
latency seed=151 prose median=12.909 p95=16.384 us nodes=1756
latency seed=151 random median=32.898 p95=45.387 us nodes=4096
latency seed=152 code median=12.819 p95=17.035 us nodes=1834
latency seed=152 logs median=12.738 p95=17.536 us nodes=1800
latency seed=152 prose median=12.799 p95=16.735 us nodes=1759
latency seed=152 random median=32.458 p95=40.509 us nodes=4096
latency seed=153 code median=12.849 p95=17.095 us nodes=1793
latency seed=153 logs median=12.889 p95=17.576 us nodes=1760
latency seed=153 prose median=12.799 p95=16.264 us nodes=1718
latency seed=153 random median=32.117 p95=35.943 us nodes=4096
latency seed=154 code median=12.824 p95=17.215 us nodes=1813
latency seed=154 logs median=12.719 p95=17.616 us nodes=1779
latency seed=154 prose median=12.909 p95=16.534 us nodes=1738
latency seed=154 random median=33.149 p95=44.746 us nodes=4096
.train hashes 150 ['0e02fa5a8c17731d2003803a09b638416ec523fd5dce62d7381c3dafb9705ab5', '2c86b849d954d9b648c81a0bf078d96d1de66990aef47d2d996d8adc6d854a49', '7137dc8f2b62f0d172d9b12529c591971687f7c0386e08e7c782f799b0476dc9']
frozen neural sha256 f509d20cd0a429edd1c077f8afd23426ad919654401ed6c06fffedc4e2284fd5
BPB seed=150 code sha256=1e5e9bcc74c068d5ce42cdd462e4152f55d81e05f5dfa368d532d15ea0d36ccb neural/ctw/geo/arith: 6.258518 3.436083 3.408257 3.368575
BPB seed=150 logs sha256=799fa3dec0faad52418ffdf2e9e824604caf25e5891e76e5a7f00477b3b81400 neural/ctw/geo/arith: 6.829227 3.702962 3.677879 3.657842
BPB seed=150 prose sha256=9b9604cd9f2fecd3ab4d66d2de11cac10af0dd7d9b6e05136e4eda02c04dfb21 neural/ctw/geo/arith: 7.088651 3.303267 3.293793 3.280582
macro 150 [6.725465306465196, 3.4807705765379424, 3.459976301813476, 3.4356666323468565]
train hashes 151 ['4a384df86c5154eb7a38d0ad9e7e1d8076706716b3e547d5fee8facf19eca7e2', '781037a7f347a21aa076b537aeb7b9910766087a8dbdece18fd76a96cc54f9c9', '6abfa5f761e6a8c32e8b45242ff1736a4b1de6984536f6d2f2a24ea62dd0767d']
frozen neural sha256 cdadb7a8bc734acb7137e56370e2bf9daf8e855c441ee449f895037adb9c3652
BPB seed=151 code sha256=4f87bde2ffea871d45e01652f05f8b0738924f94bad493a5af49ca88ae91e611 neural/ctw/geo/arith: 6.719677 3.444234 3.425478 3.383357
BPB seed=151 logs sha256=7035a55d622f2054dcc5ae9e63b3861d1149e2ceb9aa5434860e808b5328d4f1 neural/ctw/geo/arith: 6.587771 3.715178 3.684194 3.661667
BPB seed=151 prose sha256=af0c826bc2fa9426451fa26af1fba51f888158a87b1beecb762ebcfca1ac751c neural/ctw/geo/arith: 7.054983 3.310665 3.300351 3.289895
macro 151 [6.787476925040623, 3.4900256421323546, 3.4700075754699142, 3.444973463725517]
train hashes 152 ['4e601da94f9700f79db9b9623f72e48876d3b18240f9003a15e5fed639ed895e', 'b16623259669491798eee6b203865f1f3ae3d1ae40a26cb7b44a762062e673a1', '3435c673755d12b28f37231c5f2099ee9220c55c222ad99f4f304834216d5e4c']
frozen neural sha256 eeada9a7e1e49a7d96982cbfe7cf7aecafaf44b53e62396183f0e93efabb1a39
BPB seed=152 code sha256=9fa23412f172e1a67982a3873be885cd1c8116a278d5d8c8ef49b6907e70c4fd neural/ctw/geo/arith: 6.522711 3.437091 3.416440 3.386983
BPB seed=152 logs sha256=b06fe6620382a4398d4688eb86bcab3a6dd252dccff26ba86cbb15abacf18bac neural/ctw/geo/arith: 6.593284 3.704131 3.672382 3.658546
BPB seed=152 prose sha256=cea1993e5b4b830b5961b94d76d257c90d88d31ed68bcfc8cf289d97a55c3e2c neural/ctw/geo/arith: 7.240195 3.304090 3.297679 3.282164
macro 152 [6.785396721988394, 3.4817708829975413, 3.4621669826756793, 3.442564281429121]
train hashes 153 ['a1768e9cf2be019c68e52b37b38cbce6aebc3608627f0c19bc8e877614b6f052', 'ebdc0f29079963bba67eacf7fc13d486035f40728bf5808ce5de444a6a8954e3', '8a13fc79b4ef82f5308e4a7a58f011c80e742d55dc46362cd940a825d3eb72d8']
frozen neural sha256 7769d3e3053d2bb75f652a00f5ce9a05f71510833c3d8ac513fd69184303862f
BPB seed=153 code sha256=0c4fc246f8ec68c058d52cb7b823053445d2b24b8219e2980fb3b371f433f069 neural/ctw/geo/arith: 6.640462 3.431596 3.410744 3.383672
BPB seed=153 logs sha256=d83ada6da8cdac78bdf69425d3bd1e7677c641f15dbff01b0bcd1b7b4546c223 neural/ctw/geo/arith: 7.006790 3.703524 3.680646 3.664109
BPB seed=153 prose sha256=24adede1b105a93d832491f03d2188c309b97385e95ced1bfd05db374fe44904 neural/ctw/geo/arith: 6.907490 3.299110 3.285314 3.274795
macro 153 [6.85158075901929, 3.4780764259395895, 3.458901452293632, 3.4408588751867524]
train hashes 154 ['9098c39843a1a1d4d68d3c090feedbec60974c63146fd99ffe88cc0ed6a8a602', '92e00ab4433617c66f36ed30e2c9beeec5f380ce328bc6276107223aca016b13', '939a54af2692f4b7d6e055307c4d46cec86b1a3c1704fc0b54c56529f35085b8']
frozen neural sha256 56ce78763597c21ca9b9a8cbe85d56f3f78a8c0b285386291631df8df18baa7a
BPB seed=154 code sha256=ccfaa91001c909b7b4d9aef780e4ded4a3afb898075ee725fe981661d378d8de neural/ctw/geo/arith: 6.515557 3.438931 3.418465 3.384895
BPB seed=154 logs sha256=12e2aa23c4bc7c048e87760462266e6bf566a8b3eb26056c7b0176ff394bd7e0 neural/ctw/geo/arith: 6.855877 3.708039 3.686208 3.671195
BPB seed=154 prose sha256=8083224b724491874c99e077929db5cbcd82db8d0b70cf54490bcc190911b854 neural/ctw/geo/arith: 7.690012 3.305367 3.302613 3.287044
macro 154 [7.02048191596957, 3.48411229453381, 3.4690953598891108, 3.447711415693899]
.
9 passed in 8.69s
```

Scored source SHA-256:
- fast_ctw_neural_hybrid.py: `b8c311c2d5c270860cff3cee01bc2ce29ac463e058b14c03c250efe9ba9637b0`
- test_fast_ctw_neural_hybrid.py: `cf96798ea3916e13d59aaccb9b896da43de6a48a701b46eb89d7380454375dd4`
- Frozen pre-run protocol SHA-256: `46fe82c3d9de57733de3c38017f1360f5f3fc3c6b50b51d3e10440010ea96ad1`
