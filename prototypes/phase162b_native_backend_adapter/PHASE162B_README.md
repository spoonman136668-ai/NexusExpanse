# Phase 162B — pinned native backend for Phase 162

## Implementation

The HTTP bridge imports the sibling `native_nexus_backend.py` lazily through `NativeHTTPBackend`, translating the typed `ModelInfo`, `SamplingConfig` and `SurgeryCandidate` contract. The adapter itself retains its standalone dictionary API for qualification. Native imports verify clean Git HEAD `25e2ad46d1c22985653cb4abca13ed84c1da2baf` and tree `280b8ddb077d8bc7d663be240e306aac70c96711` before use. Run native from a separate checkout, not the prototype branch's older native source. See sibling `PHASE162_README.md` for launch and qualification.

Pinned native calls:

- `snapshot_io.read_snapshot(path, limit, expected=None)` validates the independent snapshot SHA-256.
- `NexusExpanseUnified.restore(payload, fast_decode=True, decode_device=device, fast_kv_cache=True, fast_bf16_decode=..., dola_layer=..., cache_dola=True)` restores the INT8 snapshot and builds the boundary cache. INT8 is storage; BF16/FP32 is actual decode compute. No claim of INT8 GPU arithmetic.
- `BoundaryKVCache.append(byte)` supplies neural next-byte logits. This path bypasses the unified reader's mixed episodic/bigram forecast; native CLI output parity using `runtime.prefill`/`runtime.step` has not been established. Neural cache decoding was retained to avoid implicit adaptation or extra mixing. Explicitly compare this against the actual e5 serving baseline before acceptance.
- `byte_decode.nucleus_byte(logs, temperature, top_p, generator)` is used for nonzero-temperature native sampling with `top_p=1.0`, a private CPU RNG and only 256 scores transferred to CPU. Greedy uses argmax. No tokenizer or donor execution.
- `forbid_donor_forward()` guards restore, generation and surgery. Generator close resets context. Failed integrity checks quarantine the runtime.
- `weight_surgery.edit_snapshots(raw, edits, anchor, edit_layers=..., null_reg=..., device=..., target_steps=28, compare_unconstrained=False)["protected"]` produces staged bytes and a verification receipt. The source snapshot stays immutable.

## Chat weight integrity and overhead

Normal generation performs no whole-weight hashing and uses a cached checkpoint digest for health. Read-only native decode runs under inference mode. Parameter/buffer identity and PyTorch version counters are checked before and after request; this detects ordinary in-place mutation without copying model tensors. It is not a cryptographic guarantee against `.data` writes or hostile native extensions. `--audit-weights` activates exact tensor hashes before/after generation for qualification; surgery always hashes the active model. Speed, native parity and exact mutation behavior on the real model remain unverified until local qualification. A single server lock and adapter lock serialize requests and surgery; clients must close generators on disconnect.

## Surgery is opt-in and staged

Do not supply surgery flags for ordinary serving. To enable, also pass `--enable-surgery-endpoint --surgery-policy /absolute/operator_policy.py --surgery-policy-sha256 <trusted digest>` to the native CLI. The trusted file defines `build_policy() -> SurgeryPolicy`. It must return a policy constructed from the owner-reviewed canonical scorer, verified projection and distinct held-out fw128 corpus paths and SHA-256s, an explicit scorer ID, and at least two increasing native upper-layer indices. The scorer callback is `score_fw128(snapshot_bytes, heldout_bytes) -> finite nonnegative BPB`. No canonical fw128 scorer or production corpus is included or substituted by synthetic scores. The operator must independently verify the scorer implements the canonical protocol; a file hash alone cannot establish scientific validity.

Native HTTP request shape when enabled: `{"edits":[{"prompt":"exact prompt","target":"exact continuation"}]}`. Native edits are not converted from arbitrary subject/fact templates. The mock programmatic test backend retains its existing subject/fact schema.

The adapter verifies protected native receipt, INT8 repack, source/anchor/candidate digests, donor calls, and both original-baseline cumulative and incremental fw128 drift <= +0.01 BPB. Candidates remain unpublished until the server calls the staged commit callback. Rejected candidates leave the prior active snapshot in place; accepted candidates update only the in-memory active pointer and its cached digest. No Git writes or snapshot file persistence. Simultaneous candidate/active runtime VRAM fit is not yet measured. No online surgery is qualified for production here.

## Source references

- https://github.com/spoonman136668-ai/NexusExpanse/blob/25e2ad46d1c22985653cb4abca13ed84c1da2baf/nexus_expanse/unified.py
- https://github.com/spoonman136668-ai/NexusExpanse/blob/25e2ad46d1c22985653cb4abca13ed84c1da2baf/nexus_expanse/boundary_compute.py
- https://github.com/spoonman136668-ai/NexusExpanse/blob/25e2ad46d1c22985653cb4abca13ed84c1da2baf/nexus_expanse/byte_decode.py
- https://github.com/spoonman136668-ai/NexusExpanse/blob/25e2ad46d1c22985653cb4abca13ed84c1da2baf/nexus_expanse/weight_surgery.py

## Qualification boundary

The combined CPU suite includes synthetic native checkpoint restore, byte stream, checksum mismatch, sampling validation, no full hash during default HTTP chat, audit hashing, staged rollback/cumulative guard, native wrapper health/model/JSON/SSE and disabled surgery tests. `NEXUS_PHASE162B_NATIVE_TESTS=1` enables the real pinned native tiny-INT8 and HTTP integration test. Its synthetic scoring negative control is not production fw128 evidence. The current container lacks the pinned Git worktree and cannot resolve github.com for a Git clone; native integration, full repository regression, live e5 framing, CUDA throughput and deployment are not verified. Do not push until the missing gates are completed. No scientific gain claimed.
