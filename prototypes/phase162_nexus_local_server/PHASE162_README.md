# Phase 162 + 162B — local OpenAI-compatible serving bridge

## Status and custody

- This bundle is a CPU-qualified integration candidate, not a deployed server.
- Target repository: `spoonman136668-ai/NexusExpanse`, `dev/prototypes` only.
- Observed prototype head: `3815e3ad37a5d543023d613de1a7cab5a9a15776`.
- Required native detached checkout: `25e2ad46d1c22985653cb4abca13ed84c1da2baf`, tree `280b8ddb077d8bc7d663be240e306aac70c96711`.
- No changes to main, tags, `nexus/`, `nexus_expanse/`, training or checkpoint files.
- No new HTTP runtime dependencies: Python standard library only. Native adapter requires existing Nexus runtime and PyTorch dependencies.
- Host strictly `127.0.0.1`; default port 8000. Mock and native CLI selectors; the old `--mock` and trusted `--snapshot --adapter` hooks remain for compatibility, with CLI surgery unavailable on either legacy path. No non-local bind override.
- Native surgery defaults to disabled. HTTP only accepts operator-authorized prompt/target edits when enabled at startup. No HTTP-supplied scorer or anchor path.

## Inputs required for actual e5 launch

The pinned native tree has no identifiable e5 SFT chat framing source. The production formatter is deliberately **not guessed**. Supply an operator-reviewed local Python file defining `format_prompt(messages) -> bytes`, copied or derived exactly from the e5 SFT data construction source, and its independently trusted SHA-256. The file is executable trusted local code, not user-supplied HTTP content. Its digest verifies identity, not semantic equivalence to the training format; owner must verify that equivalence. Supply the checkpoint digest from its immutable export receipt, not from an untrusted copy of the checkpoint itself.

Set these environment variables in WSL2 (absolute paths):

- `PROTOTYPES`: isolated dev/prototypes checkout root containing both extracted directories.
- `NEXUS78B`: clean detached native checkout at the exact required commit.
- `E5_CHECKPOINT`: path to `v316_122m_p71_wsl2_fp8_e5_sft_int8.pt` outside both worktrees.
- `E5_SHA256`: independently verified snapshot SHA-256.
- `E5_FORMATTER`: owner-reviewed e5 formatter Python file outside the pinned checkout.
- `E5_FORMATTER_SHA256`: independently verified formatter SHA-256.

## One-line WSL2 native launch

Run only after Run 5 and its Post-e5 Victory Lap watcher have both completed cleanly and GPU VRAM is idle. No GPU smoke test or deployment has been executed in this bundle.

```bash
PYTHONPATH="$NEXUS78B" ~/nexus_wsl_venv/bin/python "$PROTOTYPES/prototypes/phase162_nexus_local_server/nexus_local_server.py" --backend native --checkpoint "$E5_CHECKPOINT" --snapshot-sha256 "$E5_SHA256" --prompt-formatter "$E5_FORMATTER" --prompt-formatter-sha256 "$E5_FORMATTER_SHA256" --device cuda --dola-layer 10 --cache-dola --host 127.0.0.1 --port 8000
```

CPU mock launch (no PyTorch import, for transport checks):

```bash
python prototypes/phase162_nexus_local_server/nexus_local_server.py --backend mock --host 127.0.0.1 --port 8000
```

## CPU qualification before push

Use an isolated worktree for dev/prototypes; do not disturb active training. Fetch and verify refs, inspect the current tree, and refuse to overwrite pre-existing unrelated changes. Unpack only the six files in the two prototype directories. Run from a neutral directory so the prototype repository's older native package cannot shadow the pinned checkout:

```bash
cd /tmp
PYTHONPATH="$NEXUS78B" NEXUS_PHASE162B_NATIVE_TESTS=1 PYTHONDONTWRITEBYTECODE=1 ~/nexus_wsl_venv/bin/python -m pytest -q -p no:cacheprovider "$PROTOTYPES/prototypes/phase162_nexus_local_server" "$PROTOTYPES/prototypes/phase162b_native_backend_adapter"
```

All tests must pass with zero skips, including the real native tiny INT8 + HTTP + surgery rollback test. The synthetic tests do not satisfy that gate. Run the required final repository regression at the exact candidate SHA/platforms per AGENTS.md before publishing. Do not run GPU work as part of CPU qualification. Review the changed-file list, ensure exactly these directories are touched, and push only a fast-forward update to dev/prototypes if all gates pass. No force push.

## HTTP usage

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_bytes":64}'
curl -N --fail http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_bytes":64,"stream":true}'
curl -i http://127.0.0.1:8000/v1/surgery -H 'Content-Type: application/json' -d '{"edits":[]}'
```

Health includes `snapshot_sha256`, `storage_dtype` (`INT8`), `compute_dtype` (`BF16` on supported CUDA, otherwise `FP32`), `device`, `donor_forward_calls`, and measured HTTP completion bytes/sec after a completed request. The model ID defaults to the snapshot filename stem. `max_tokens`, `max_completion_tokens` and `max_bytes` are byte-count aliases (not subword tokens). Native generation limits prompts and completions to 4096 bytes each. Temperature and seed are request-local; DoLa is `-1` or `10`. Unsupported extensions are rejected before response streaming. SSE uses incremental UTF-8 decoding, stops across chunks, replacement for invalid interior sequences and discards incomplete terminal code points. This is valid UTF-8 transport, not a guarantee that the underlying byte model always generates valid Unicode. A failed stream may include an SSE error frame; a `[DONE]` alone is insufficient to establish success.

## Smoke acceptance (not yet executed)

Verify the above HTTP calls, JSON and SSE parity for matched seed/temperature, no error frames, `/v1/surgery` 403, donor calls zero, expected checkpoint hash, BF16 compute, actual generation throughput and peak GPU VRAM below 10,240 MiB. Capture GPU process allocation/peak using the local approved measurement procedure and stop the test server cleanly. Record exact source/checkpoint hashes and results. No throughput or memory target has been measured here.
