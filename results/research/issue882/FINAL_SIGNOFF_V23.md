# FINAL_SIGNOFF_V23 — K_geo v23 paper and AE sign-off

Repo SHA `e59d403c03e2bd1b02567001f7c24d4dcc5be181`

## FINAL_SIGNOFF_PASS = true

| milestone | status | key values |
|---|---|---|
| five-motif Stage2/3/4 runs and R2 | **PASS** | stage4_all_pass=True; ledger_overall=PASS |
| shared operator re-verification (#855) | **PASS** | kernel_weight_error=0.0; model_files_matching=20; model_files_all_match=True |
| three-stage Pareto refutations (#849/#853/#861) | **PASS** | total_rows=29; three_stage_rows=17; three_stage_all_refuted=True; history_supported_diagnostics=6 |
| paper, figures and external comparison | **PASS** | pdf_sha256=4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3; figure_pairs=4; external_rows=27 |
| AE one-command verification (#877) | **PASS** | ae_ready=True; suites=11; passed=41; failed=0; skipped=0 |
| camera-ready compliance and release archive (#879/#880/#881) | **PASS** | camera_verdict=CAMERA_READY; camera_primary_files=250; camera_absolute_path_hits=0; release_files=379; release_tree_digest=b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b; tar_sha256=8d043ad7020fb68366dab25fe3928c1aacc5a86efdb1edeff32eb3c829e402ef; tar_bytes=6809600; tar_verdict=DETERMINISTIC_MATCH |

## Notes

- The 29-row refutation matrix contains 17 three-stage hypotheses (midstream #849, downstream #853, upstream #861), all REFUTED, plus 12 history-stage diagnostic rows: 6 SUPPORTED findings that were reused in the design and 6 refuted variants. No alternative mechanism survives.
- All values were extracted read-only from the issue855/857/859/863/869/873/875/877/879/880/881 evidence.
