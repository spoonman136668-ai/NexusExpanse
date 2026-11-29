# Phase 29 VICReg and scaled assimilation DEV preregistration

Base v2.6.0 at `f88539bca8d464c74ef841f0c03b4335724c0eca`. Commit this protocol, the scorer, implementation and offline tests before scoring. Run the scorer once on that clean commit. Publish its full result, including any failed gates, in the follow-up evidence commit.

## Matched CPU comparison

- Use seeds 4001–4005. For every seed train two identical width-32, two-layer, four-head dense attention models via `cli train` with FP32 SDPA, a context of 64, two epochs, 32 optimizer steps per epoch, four examples per batch, AdamW at 0.003 and the existing clipping and weight decay. Both runs use the same seeded data order and initialization. Set `--vicreg-weight 0.0` and `0.05` respectively. The variance and covariance coefficients stay at 1.0 and 0.04.
- Read source bytes at the pinned v2.6.0 commit. FIT concatenates up to the first 8,193 bytes each of `docs/RESEARCH.md` and `nexus_expanse/memory.py`. CHECK takes the first 32 eligible, nonoverlapping 65-byte spans each from `docs/ARCHITECTURE_V1.md` and `nexus_expanse/verified_search.py`. A span is eligible when its inclusion adds no exact 32-byte overlap with FIT, including the join. Freeze both resulting byte streams and their SHA-256s. CHECK contributes no optimizer updates.
- Evaluate both FP32 archives on all 64 CHECK records. Compute pooled bits per target byte over all 64 transitions per record. Measure pre-norm effective rank as exp of the Shannon entropy of the positive covariance eigenvalues normalized to sum to one. Measure dead channels as sample standard deviation below 0.1. Covariance and metrics use FP64.
- Greedily generate 128 bytes from the first 32 bytes of CHECK records 0, 16, 32 and 48 with always-wake and no episodic memory. Report the mean fraction of unique overlapping eight-byte n-grams in the continuation over the four prompts. Higher is less repetitive.

**PASS** requires strict effective-rank gains in at least 4/5 paired seeds, a mean treated-minus-baseline BPB of at most +0.05, and a mean treated-minus-baseline unique eight-gram ratio of at least zero. Any missed condition gives **FAIL**. Report each seed and the rank, BPB, dead-channel and repetition measurements in full. The result is a small offline comparison and leaves larger-model, CUDA and independent scientific qualification open.

## Engineering

Check exact `0.0` causal logits through a common prefix and an isolated prefix, using 20 independent perturbation seeds per trained VICReg model for 100 total. Require zero donor forward calls. Use matched two-epoch CLI runs at seed 4001 with gradient accumulation of two for bit-identical uninterrupted and one-epoch-slice resume. Require matching epoch checkpoint hashes, state hashes, and INT8 archive bytes, `cold_equal: true`, and exact CPU INT8 restore. The unit suite checks the original disabled objective and gradients, valid-target masking, BF16 with FP32 penalty reductions, and verified 512×8 and 1024×16 INT8 standalone skills from streamed offline shards with 16 attention heads.
