# Research evidence archive — 2026-12-13

Archive-only branch, based on dev/prototypes at e74951383941d389294e0216636691623f6a5876. No runtime changes, training, scientific seed use, promotion or deployment. This public branch holds selected non-holdout DEV metrics and custody references only; full binary archives, evaluation fixtures and checkpoints remain external under the repository's artifact custody policy. No source deletion is justified by a partial export.

## Phase 339 DEV results

Original archive | Bytes | SHA-256 | Internal manifest verified
---|---:|---|---:
phase339c_dev.zip | 28294489 | ebdf8872a99d2c3b49fdff7771e8dfd44c52faec9146bf137389708c8ab76fcf | 105/105
phase339d_dev.zip | 28893596 | d24f151ecc0aba421b8b73682e3dc3da40dad3aacf7c6789a04c79fc72b97db3 | 108/108
phase339e_dev.zip | 67418480 | a969a1ac449a0e2ef1505215b4c5677d8e8b14c055fc54321e460ce2e76881fa | 209/209

Original archive paths: Library root, same basenames. Archive hashes computed directly from downloaded bytes. SHA256SUMS members independently checked against ZIP entries. These checks establish integrity, not independent reproduction of the experiments.

Exported scorecard | Original SHA-256 | Original Git blob SHA-1
---|---|---
[339C](phase339/phase339c_scorecard.csv) | 9a04823d09519b58dd046777eda67e6b8d312959647e2e15f130fac7d3e2bcc5 | 5466875e8e14bdb15cc7729672f3bb01e2348068
[339D](phase339/phase339d_scorecard.csv) | a16cbe6e389370eb7c642c88de103a07787a0eacd6b38d84c96030ee92a60742 | ac6862eea6b778ce9a77a743b8ce6ca4dac2c77c
[339E](phase339/phase339e_scorecard.csv) | 68e054dfec195db6dc3762ed4e9cec862b17c2970ed0ce6453516850c6ebb970 | 384f41731c921806bfad173bdfebe7f722099122

The scorecards were extracted from run/ inside each matching ZIP. Original CRLF preserved. GitHub read-back and Git blob IDs matched the extracted original bytes. The same 339C scorecard also appeared in the 339D ZIP; only one copy is committed.

## Lessons from original run/REPORT.md and scorecards

- 339C: engineering reported PASS; DEV NO-GO. Widening improved code but worsened aggregate (3.315414 vs C000 3.306331) and exceeded the prose cap.
- 339D: engineering reported PASS; DEV NO-GO. Reallocated bank capacity to shared FFN, reaching 3.305089 BPB (+0.037574% vs C000), too small for the frozen gain threshold. SHAM and domain gates passed.
- 339E: engineering reported PASS; stage 0 stop. Arm A 3.304735 BPB (+0.048276% vs C000, +0.126302% vs SHAM). Better routing balance did not imply better prediction in B/C. Reused DEV fixture; no scientific gain demonstrated.
- All three: no scientific seeds consumed according to original reports; no new scientific experiments performed for this archival operation. No native fusion or deployment claimed.

## Retention

Full originals remain required for reproducibility and recovery. A scorecard plus archive digest is not a backup of the archive. Do not remove Library originals until a complete authorized external copy has been independently retrieved and hash-matched. No trading or Mind-Palace records belong on this branch. Do not merge into main as part of archiving.
