# Batch metrics migration, 2026-12-13

23 distinct numeric scorecard projections, 262 data rows; 28 source reads. All projections are derived from Library parsed CSV representations, not raw-byte copies. Only numeric metrics and restricted experiment labels were retained; fixture, checkpoint, seed, corpus, path and credential-like columns were excluded. Identical projections are deduplicated. Source originals remain required. No claims of scientific reproduction.

## Phase 342 source reports

342A: DEV NO-GO; MoS aggregate 3.663793484 vs C000 3.306331237; SurpriseDecay 3.306263725 with code and both OOD regressions. No stage 1 release. 342B: SkipGramCache DEV 3.183990677 vs baseline 3.306331277, +3.700192% DEV, +6.989162% and +3.333770% on two OOD diagnostic panels, +4.001434% vs SHAM. Native cache/reference parity reported 0.0; median paired wall ratio 0.965954913 (32 pairs), persistent state 6,720 B. Engineering reference/native evidence reported PASS; scientific qualification unverified; incumbent remains C000. Original phase342a_report.md and phase342b_report.md retained in Library. These are reported results, not experiments rerun for archiving.
