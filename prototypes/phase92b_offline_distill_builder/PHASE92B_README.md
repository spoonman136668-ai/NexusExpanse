# Phase 92B — offline BPE → UTF-8 teacher-cache builder

**Status:** standalone development fixture only. No real teacher, GPU export, Nexus training, native regression, or scientific acceptance has been run. Baseline Phase 92: `03f8f8b759f5d3e1d30c96bcd98482a90d0f354e`. Observed `dev/prototypes`: `3815e3ad37a5d543023d613de1a7cab5a9a15776`. This directory is self-contained; no modifications to Phase 92, `nexus/`, main, runtime, or checkpoints.

## Install / test

Python 3.10+ with PyTorch; pytest is needed only for tests. For the real adapter, install compatible CUDA PyTorch, Transformers and safetensors in the **exporter** environment in advance, and stage a complete local safetensors model directory. Do not install teacher dependencies in the student environment. No downloads occur inside the builder; no remote code, pickle weights, paid APIs or external service. Use WSL2 with NVIDIA CUDA working and the intended GPU selected. Check model license and source custody independently.

From repository root:

```bash
python -m pytest -q prototypes/phase92b_offline_distill_builder/test_build_offline_distill_cache.py
```

## Input contract

`train.json` is an ordered JSON array, paths relative to the manifest:

```json
[
  {"path":"train/prose-000.txt","domain":"prose"},
  {"path":"train/code-000.txt","domain":"code"},
  {"path":"train/instruction-000.txt","domain":"instruction"},
  {"path":"train/math-000.txt","domain":"math"},
  {"path":"train/calibration-000.txt","domain":"calibration"}
]
```

Each file is an independent strictly valid UTF-8 document. All five domains must have positive selected bytes. Label math/formal verification as `math`. Use independently classified and ordered sources, interleaved such that the selected prefix is generalist. Default maximum document size is 128 raw bytes, **not tokens**. Prepare your own bounded, independently reset documents before building; do not assume these resets are equivalent to long-context training. `--max-bytes` caps selected raw input, truncating only the last selected document at a complete UTF-8 codepoint. It does not synthesize data or promise to fill the cap. Empty/truncated-away data or a missing selected domain fails closed. Use immutable inputs; concurrent changes during audit/build are unsupported.

`eval.json` is an ordered nonempty JSON array, e.g. `[{"path":"eval/sealed.txt"},{"path":"eval/fw128.txt"},{"path":"eval/fw192.txt"},{"path":"eval/eval_ladder_pack.jsonl"},{"path":"eval/livebench_official.jsonl"}]`. Include **every** protected stream, exact serialized benchmark context, and every DEV/TEST/anchor source excluded from export; a manifest cannot discover omitted holdouts. The audit compares literal 32-byte windows, including windows across the specified file order on both sides; no hash collision approximation. Held-out files can be arbitrary bytes. Uses an in-memory set of exact held-out windows; large holdouts may exhaust host RAM. Corpus source-family, near-duplicate, semantic, teacher-pretraining contamination and actual repeated training exposure require independent audits. Training sampler must independently maintain <=15% math among actual loss-bearing bytes.

## One-command WSL2 launch recipes

These commands assume the repository root is current, the JSON manifests exist under `$HOME/nexus_data`, and a local Llama-3.2-1B safetensors model exists at `$HOME/models/Llama-3.2-1B`. It must provide a fast, reversible ByteLevel BPE tokenizer and a special BOS ID. Use the local path, not a Hub ID. For Qwen models without configured BOS, explicitly select a verified special document-start ID from the pinned tokenizer/model config using `--bos-id ID`. Unsupported decoders or unknown mappings fail closed; no generic claim for every HuggingFace teacher. Prefer a 1B/1.5B teacher initially; 3B FP16 may exceed the allocator budget.

**500 MB raw corpus target** (decimal MB; maximum 14 GB binary payload, plus metadata):

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python prototypes/phase92b_offline_distill_builder/build_offline_distill_cache.py --teacher-dir "$HOME/models/Llama-3.2-1B" --train-manifest "$HOME/nexus_data/train.json" --eval-manifest "$HOME/nexus_data/eval.json" --out "$HOME/nexus_out/phase92b_500mb_raw" --max-bytes 500000000 --top-k 8 --shard-rows 65536 --max-document-bytes 128 --max-context 256 --max-states 4096 --max-calls 100000 --vram-gib 7.5 --resume
```

**500 MB binary cache payload target** (at most 499,999,976 bytes, metadata extra):

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python prototypes/phase92b_offline_distill_builder/build_offline_distill_cache.py --teacher-dir "$HOME/models/Llama-3.2-1B" --train-manifest "$HOME/nexus_data/train.json" --eval-manifest "$HOME/nexus_data/eval.json" --out "$HOME/nexus_out/phase92b_500mb_payload" --max-bytes 17857142 --top-k 8 --shard-rows 65536 --max-document-bytes 128 --max-context 256 --max-states 4096 --max-calls 100000 --vram-gib 7.5 --resume
```

**Important:** these are launch recipes, not qualified throughput guarantees. Exact all-history marginalization has exponential worst-case complexity. On dense BPE softmax, even a short document can exceed 4096 compatible token histories. The command may stop before producing even one committed shard. Raising the state cap does not establish feasibility. Start with `--preflight-only` appended to either command (no model loading, no output writes), then use a separate small five-domain pilot dataset and output directory with an authorized bounded budget before attempting the target. Do not silently switch to a canonical-segmentation approximation. A separately preregistered approximate exporter with measured error would be a future experiment, not exact Phase 92B. The present Python document index, journal rewrite and per-byte serialization are not profiled or scalable-qualified at 500 MB. No actual WSL2/CUDA timing, VRAM or throughput receipt exists.

For CPU smoke testing, replace `--teacher-dir ...` with `--mock` and use a small disjoint fixture corpus. The mock generates deterministic logits from history and includes overlapping and aliased tokens and partial UTF-8 paths. The CLI reads no teacher during preflight, and the reader has no teacher constructor or call. Real GPU memory: PyTorch allocator fraction is capped at 7.5 GiB by default, checks `max_memory_reserved`, records peak allocated/reserved in the CLI receipt, and fails on OOM. CUDA context/driver/external memory is not counted by these metrics; separately measure total process GPU memory to certify strict <8 GiB. No offload, no context sliding, no quantization dependency, no promise 3B fits.

## Exact semantics (T=1)

Define a teacher token history `h`, a nonempty reversible byte string `v_i` for each admitted token ID, and `p(i|h)` as softmax restricted to admitted IDs. All special IDs, padded/unmapped logits and EOS are excluded **by explicit per-token conditioning**. This is a different process from the original unrestricted EOS-aware model. It is not full unconditioned teacher likelihood. BOS is explicitly pinned. Use raw ByteLevel inverse mapping, not per-token Unicode decoding (which would replace partial UTF-8). Added tokens only accepted when their reversible mapping is unambiguous. Other tokenizers require a separately verified adapter.

For a single token, the product of prefix edge probabilities, STOP, and alias selection equals `p(i|h)`. A product of 256-way byte probabilities alone is not generally a selected-token probability: a shorter token may be a prefix of a longer one, and multiple IDs may decode to identical bytes. For a stream, maintain a posterior over `(selected history, pending bytes)` after each observed byte. At a boundary, draw from the full admitted vocabulary, aggregate all next-byte mass and retain all matching histories; inside a token, its next pending byte is deterministic. Normalize by observed evidence; emit the row **before** consuming the current byte. The product of the observed byte conditionals equals the **marginal stream-prefix likelihood** under the declared conditioned process, summing over every compatible segmentation. Test oracle independently enumerates short stream prefixes; tests check every fixture prefix, token STOP/alias and direct prefix-free identities across ASCII/code/CJK/emoji. The `<=1e-5` gate is tested before compression (fixtures use tighter tolerances); FP64 cannot certify arbitrary long underflowed products. No future bytes enter earlier rows. Zero-probability observations, nonfinite logits, underflow, unsupported mappings, state/call/context cap failures abort. Model FP16 logits are the starting evidence; FP64 marginalization is exact up to numerical rounding relative to those logits, not an exact representation of full-precision teacher weights.

## Shards, resume and integrity

- Each little-endian record is `<8B8ef`: 8 uint8 IDs, 8 FP16 probabilities, one FP32 original omitted-tail mass. Exactly **28 bytes/input byte**, no per-row header. Tie-break: smaller byte ID. Uniform omitted-tail reconstruction and FP16 rounding are lossy; chain-rule exactness does **not** apply to compressed reconstructed distributions. Phase 92 loss rescales top mass to `1-tail` and spreads tail uniformly over the remaining 248 bytes. Measure dense-vs-sparse error before scientific use.
- `shard_0000.bin`, etc., contain contiguous document-aligned records; never split a document across shards. `progress.json` journals frozen metadata, source hashes, teacher asset hashes, vocabulary hash, exporter source hash, context and budgets, completed shard offsets/counts, committed calls and SHA-256. `manifest.json` plus `manifest.sha256` are only published after all shards complete. CLI prints payload and total file bytes per selected input byte, completed and current-process offline calls, manifest digest and CUDA peaks. Metadata size depends on document count; 500 MB payload is not a 500 MB total disk cap.
- Resume with identical inputs/configuration/code/model files and the same `--out`. Committed shards are rehashed and never recomputed. An interrupted or renamed-but-not-journaled shard is rebuilt on explicitly requested resume; at most one unfinished shard is lost in normal single-writer interruption. An uncatchable process exit can leave `.writer.lock`; inspect actual process status and custody before removing that lock manually. Never remove the lock while a writer is active. Progress is locally trusted, not signed. Corrupted committed shards or changed frozen metadata reject resume. For an already complete cache, API resume validates and performs zero forward calls (CLI still initializes the teacher). Counts in final manifest are **committed** calls; aborted attempts are not included, and incomplete-shard rework may repeat calls. Keep external process receipts for failed attempts. No concurrent writer or adversarial mutation support. Keep output directory immutable after publication. Do not use a partially published directory as a student cache.
- Externally record the printed manifest SHA-256 in your run custody; a co-located checksum alone is not an authenticity proof. Hashes authenticate bytes relative to a trusted pin, not teacher quality or causality. File paths and hashes are local only; no upload of model or corpus assets.

## Phase 92 student interface

```python
from build_offline_distill_cache import StudentCacheReader
# Phase 92's ByteKLDistillationLoss is unchanged, T=1 only.
reader = StudentCacheReader(cache_dir, expected_manifest_sha256=externally_pinned_digest)
rows = reader.read_document(doc_index, exact_document_bytes, start=1,
                            length=len(exact_document_bytes)-1)
# rows.ids: uint8 [T,8]; rows.probabilities: float16 [T,8];
# rows.tail_mass: float32 [T]; rows.temperature: 1.0
# criterion(logits, targets, rows.to(logits.device))
```

A row at offset j predicts `data[j]` from `data[:j]`. Match context and reset policy exactly, do not join documents; BOS-only row 0 may be excluded if student has no matching BOS context. `StudentCacheReader` returns a structurally compatible `CachedByteBatch`, not Phase 92's original single-file `records.bin` layout. Native integration is **unverified**, and no existing source changed. Verify actual sampler, flag-off bypass, dense-vs-sparse loss, BF16/CUDA, full platform regressions, protected anchor/eval provenance, and independent first-use authorization before native training. Keep teacher libraries and weights out of the student process; zero donor calls in the reader fixture does not establish instrumentation of actual Nexus training.

## Qualification and limits

ENGINEERING: standalone CPU only, test command above. SCIENTIFIC: UNVERIFIED (no actual model export, no BPB/retention/transfer gain). DEPLOYMENT: NOT DEPLOYED. Native 1,172+ tests, 100 prefix-causality probes, native INT8 replay, anchor drift and safety suites were not run. No real corpus or holdouts were available. Follow `AGENTS.md` and Phase 92 falsification contract. No automatic promotions, controller changes, runner dispatches, or main changes. A full production exact exporter may be infeasible under the stated budget; bounded approximation requires separate authorization and controls.
