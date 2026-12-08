# Phase 169B — loss-budgeted routing

ENGINEERING: PASS on completed scope (22 tests, 4 seeds). SCIENTIFIC: UNVERIFIED (required 5/5 not completed). DEPLOYMENT: NOT_AUTHORIZED.

Phase 169 original archive SHA-256 verified unchanged: `5fb401bf15019b76167b80060d7669c61e50704bdf0304b7836e765dd966cebd`. The reference training module is copied verbatim. Fresh seeds reproduce the original training procedure, not the old seeds’ weights. All arms within a seed share exact same independently trained quantized banks. No joint retraining.

Risk calibration: 1,024 separate synthetic anchor records, no shared 32-byte windows with original corpus splits within each seed. Search fixed quantile thresholds and smoothstep ramps; maximize incremental specialist calibration gain subject to mean positive per-record BPB harm <=0.001 per cartridge, combined and incremental harm <=0.005. Reject useless additions. Fifth admission does not alter old keys. Match original hard router on same weights and test data; original hard router uses its original 64-anchor calibration slice, so increased sample size and loss-budgeted routing effects are not separately identified. No test scores used to select thresholds.

## Custody

Preregistration hash frozen locally before scoring; not a committed Git preregistration. Repository tree, native baseline, native regression and external holdouts unverified. No repo changes, GPU execution, deployment or independent reproduction. Original Phase 169 receipt untouched. CPU PyTorch 2.10.0+cpu, one thread, deterministic algorithms. Seed 16912 began but execution timed out, no result was persisted. No replay. `continue_untouched.py` is a custody-only continuation wrapper, not a change to preregistered training or gates. `partial_results.json` is deliberately not a complete five-seed result.

## Run

For a new authorized trial in a clean directory, freeze protocol then run benchmark. Do not execute on this consumed receipt directory. `python -m pytest -q` executes standalone regression. See JSON for exact calibration and corpus hashes, original and modified routing BPB, cartridge hashes and gates.

## Full per-seed BPB

| Seed | Domain | Base | Mean merge | Oracle | Modular | After fifth | Route accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| 16911 | Code | 1.752816975 | 2.022349188 | 1.681254022 | 1.681254022 | 1.681254022 | 100.000000% |
| 16911 | Math | 2.633813442 | 2.807105114 | 2.403498769 | 2.403430619 | 2.403430619 | 100.000000% |
| 16911 | Prose | 0.780642968 | 0.846226124 | 0.769783570 | 0.770508241 | 0.770508241 | 98.958331% |
| 16911 | Structured/JSON | 1.570764989 | 1.759642175 | 1.537463205 | 1.537463205 | 1.537463205 | 100.000000% |
| 16911 | Anchor | 0.871528966 | 1.044758037 | 0.871528966 | 0.872385784 | 0.872385784 | 98.958331% |
| 16911 | CSV | 5.739815716 | — | 3.991700194 | 3.991700194 | 3.991700194 | 100.000000% |
| 16913 | Code | 1.757880196 | 2.001153336 | 1.679840032 | 1.679840032 | 1.679840032 | 100.000000% |
| 16913 | Math | 2.557444831 | 2.638711117 | 2.343201853 | 2.343201853 | 2.343201853 | 100.000000% |
| 16913 | Prose | 0.793493897 | 0.861759784 | 0.770568981 | 0.771233469 | 0.771233469 | 98.958331% |
| 16913 | Structured/JSON | 1.610497965 | 1.966715352 | 1.561862160 | 1.561862160 | 1.561862160 | 100.000000% |
| 16913 | Anchor | 0.870788639 | 1.047612908 | 0.870788639 | 0.870837758 | 0.870837758 | 96.875000% |
| 16913 | CSV | 5.838398471 | — | 4.066889207 | 4.066889207 | 4.066889207 | 100.000000% |
| 16914 | Code | 1.732577657 | 1.959028827 | 1.681428168 | 1.681361637 | 1.681361637 | 100.000000% |
| 16914 | Math | 2.583683213 | 2.714509037 | 2.369481184 | 2.369481184 | 2.369481184 | 100.000000% |
| 16914 | Prose | 0.769297224 | 0.827454337 | 0.759179976 | 0.759179976 | 0.759179976 | 100.000000% |
| 16914 | Structured/JSON | 1.620798332 | 1.879456452 | 1.569538425 | 1.569538425 | 1.569538425 | 100.000000% |
| 16914 | Anchor | 0.869096668 | 1.013285658 | 0.869096668 | 0.869092192 | 0.869092192 | 98.958331% |
| 16914 | CSV | 5.799686668 | — | 4.024144273 | 4.024144273 | 4.024144273 | 100.000000% |
| 16915 | Code | 1.742970018 | 1.963864508 | 1.673380640 | 1.673380640 | 1.673380640 | 100.000000% |
| 16915 | Math | 2.605461626 | 2.703597824 | 2.406381876 | 2.406331512 | 2.406331512 | 100.000000% |
| 16915 | Prose | 0.781697736 | 0.848170215 | 0.764930989 | 0.764881489 | 0.764881489 | 100.000000% |
| 16915 | Structured/JSON | 1.588525084 | 1.818466204 | 1.541930261 | 1.541930261 | 1.541930261 | 100.000000% |
| 16915 | Anchor | 0.871874469 | 1.016030056 | 0.871874469 | 0.876126434 | 0.876126434 | 98.958331% |
| 16915 | CSV | 5.858179854 | — | 4.010252851 | 4.010252851 | 4.010252851 | 100.000000% |

## Gates

| Gate | Completed passes | Required |
|---|---:|---:|
| base_immutable | 4 | 5 |
| bank_immutable | 4 | 5 |
| int8_replay | 4 | 5 |
| prefix100 | 4 | 5 |
| remove_replay | 4 | 5 |
| keys_immutable | 4 | 5 |
| math_exposure_cap | 4 | 5 |
| oracle_gain_positive | 4 | 5 |
| retention | 4 | 5 |
| beats_mean | 4 | 5 |
| interference | 4 | 5 |
| anchor_before | 4 | 5 |
| anchor_after | 4 | 5 |
| anchor | 4 | 5 |
| swap_drift | 4 | 5 |
| admission | 4 | 5 |
| retention_after_fifth | 4 | 5 |
| fifth_retention | 4 | 5 |
