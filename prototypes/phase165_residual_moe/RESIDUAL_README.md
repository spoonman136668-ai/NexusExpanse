# Phase 165 shared-base residual MoE — local DEV candidate

**Not committed, not a native checkpoint acceptance, not a release.** Apply only after repository pre-phase checklist is satisfied, in a clean worktree based on `f2be574d721b4e677d3d2fe2eeaa585c3e0ef032`. These are additive files, not a replacement for the original Phase 165 `nextgen_core.py`/`snapshot.py` or Phase 162/Radix bridge. The new neural-only snapshot format is deliberately distinct. Native runtime cursor, adaptive memory, and original radix adapter compatibility are not implemented. Phase 80 centered routing and native boundary geometry were adapted from pinned sources (not wholesale ported).

Full-width fixture with untied head and 2048 context: 123,262,481 original parameters + 201,440,256 residual/motif/router parameters = 324,702,737. Native actual count depends on checkpoint context and readout. Each residual expert has hidden width 1024, its output projection zeroed; router jitter restricted to 0..0.001. FP32 parity checks use physical lower ring ordering to match native wrap; BF16 cache is a separate mode. Native context below 1024 fails closed in full CLI. Training-only checkpointing is enabled through `model.grad_checkpoint=True`; the optional optimizer factory is not an installed or qualified 8-bit backend.

## Reproduce local fixture evidence

From this directory:

```sh
python -m pytest -q -W error -p no:anyio test_residual_upcycler.py test_residual_snapshot_dev.py
python -W error router_health_dev.py
python -W error full_width_fixture_dev.py
```

The first pytest attempt failed due to argsort keyword syntax; its log is preserved. Final result: 11 passed, 10.42 s, 5/5 frozen router seeds, full-width fixture smoke 0.0 on 3 bytes. Full-width smoke is a supplemental engineering test, not the frozen scientific protocol. Final synthetic probe repeated for final source validation, same seeds and thresholds; initial receipts and source are preserved. Native snapshot codec copy in `dev_fixtures/` has verified Git blob SHA `31174e37aaab1adb7e8903b3061c6be39902170f`. The reduced model factory is synthetic, not the actual native implementation. No donor interface exists in the fixture; native donor guard not exercised. No real corpus, GPU, holdout, or checkpoint used.

## Native and target GPU qualification (not run)

After authentic anchor/baseline, exclusion manifests, and actual checkpoint custody are verified and an owner-authorized isolated worktree exists, run from repository root (WSL/Linux; for PowerShell set `$env:PYTHONPATH=(Get-Location).Path`):

```sh
export PYTHONPATH=.
python -m pytest -W error
python -m pytest -W error prototypes/phase165_v317_nextgen_core/native_integration_gate.py
python -W error prototypes/phase165_v317_nextgen_core/upcycle_cli.py /absolute/source.pt --source-sha256 ACTUAL_SHA256 --out /external/new-residual.int8
```

CLI uses the actual pinned `snapshot_io.read_snapshot` and `NexusExpanseUnified.restore`, checks FP32 native neural logits, prefix probes and native donor guard, then verifies quantized-reference replay and bit-exact repack before publishing output. Does not migrate native runtime adaptive state or claim FP32 vs INT8 exactness. The full-width native CLI holds multiple models and can require several GiB host RAM. Use only authenticated local source artifacts. Run CUDA allocator qualification on authorized target runner in separate processes, one per sequence length (384/512/1024), using `gpu_memory_gate.py` with explicit `--owner-authorized`, `--source-sha256` and `--seq`. No automatic runner dispatch. The GPU script uses synthetic worst-boundary bytes, AdamW foreach=False; no quality scoring. Real-science qualification requires a committed frozen protocol and source manifests; see `RESIDUAL_DEV_PROTOCOL.md`.

Source readback: main `6add32128306c4bfed0f84473e002e57605a5d7b`; Phase 71 unchanged; v3.16.0 tag object `70bb5bf70e985e1e03c31ff9b6401cb76376ca74`; dev/prototypes advanced to `b8a01b008ad9886378961431275e35b4d1661a08` during work, but every Phase 165 prototype file blob unchanged. Requested branch absent. No remote refs modified. No runner/CI authority inferred. Local Python/PyTorch results only; exact native checkout unavailable in sandbox (GitHub DNS unreachable). See logs and manifest.
