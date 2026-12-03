# Phase 61 CPU development protocol

Phase 61 tests whether one shared fast-weight matrix bank at the top of a local byte transformer improves exact recall of distant facts. The engineering checks cover byte-level causality, architectural and CLI compatibility, bounded inference state, and portable INT8 replay.

## Frozen comparison

- Seeds 7301, 7302, 7303, 7304, and 7305. CPU with one PyTorch thread, deterministic algorithms, and `PYTHONHASHSEED=0`.
- Each arm uses a 32-wide, two-layer transformer with four local attention heads, an eight-byte local window, identical initial shared weights and byte embedding positions, and identical minibatches. The control uses the same rolling KV and per-byte kernels with the shared matrix disabled. The enabled arm uses four fast-weight slots of width eight, four observed bytes per write, and both layers read the same state.
- Each example is a new raw-byte stream. Each batch balances single-fact retrieval and two-key variable binding. Independently sampled values are separated from the query by filler at two, three, or four times the local window, with the queried value outside the two-layer local receptive field. Both arms see the same input bytes. Counterbalanced domains, independently generated FIT/CHECK streams and no test-time training.
- Both arms take 48 AdamW updates, learning rate 0.003, eight streams per update. Train next-byte cross-entropy at the designated answer position. Evaluate 96 held-out streams per seed, with greedy exact-byte recall and mean target-byte BPB. Record domain counts. The runner records one timed train and evaluation loop for each arm, alternating execution order by seed. Setup, fixture generation, and engineering checks are outside both timed loops.
- Per seed, the enabled arm must improve exact recall by at least 20 percentage points, reduce target BPB, and have both training and evaluation times at most 1.15 times baseline. The five-seed DEV gate needs at least four passes. No tuning or repeated scoring on these seeds.
- Engineering prerequisites are exact INT8 replay, exactly zero full vs. cached difference, exactly zero difference in logits and hidden states across 100 prefix probes, constant allocated inference cache sizes at 512, 2048 and 4096 observed bytes, zero donor forward calls, and a full bare offline regression pass. Flag-off comparison uses the pinned clean v3.15.0 checkout, a fixed hash seed, and removes timing and commit identity fields from CLI and ledger comparisons.

## Running and scope

From the clean freeze commit, run `PYTHONHASHSEED=0 python benchmarks/phase61_uttt_chunk_memory_gate.py --release /path/to/clean-v3.15.0 --out /path/outside/checkout/phase61.json`. Run bare offline `pytest -q` and both variants of `benchmarks/prefix_causality_dev.py` as separate engineering checks. The seed receipt binds the frozen commit, tree, runner and protocol. Preserve all recorded results, including a failed gate.

The enabled ring wraps learned positions as bytes arrive and evicts one byte at a time. All layers read the previous completed chunk's matrix. The writer pools an entire chunk of observed final hidden states for a single bounded update. The constant-memory claim applies to inference KV and fast-weight state. Training retains autograd activations for the supplied training sequence. This is a synthetic CPU DEV experiment with no GPU timing, production-domain recall, or independent qualification claim.
