# #1198 receipt alignment and white-box review

## Receipt corrections

- `issue1195/STATUS.json` candidate is
  `stage2_RQ-VAE/TIGER_2018_graphm4_cycleweight_rq`; the old
  `cycle4_rq` path was a stale concurrent draft and is absent.
- `issue1195` canonical full log is `39 passed`; close text and
  `STATUS.full_tests` agree.  The host target test now uses
  `@pytest.mark.skipif`, and no-host evidence is `38 passed, 1 skipped`.
- `issue1193/STATUS.json` now records `sha_gate_tests.passed=11`, matching
  `pytest_sha_gates.txt` (`11 passed in 1.02s`).
- `issue1194` verifies under both current-HEAD and `--historical`; no
  `.gitignore` conflict remains.
- `issue1193`, `issue1194`, `issue1195`, `issue1196`, `issue1197` all pass
  `verify_receipts.py` at the current commit.

## White-box checks

- #1196: Balanced Forman candidate edges are screened before hard-motif
  removal; held-out transitions come only from `train.parquet`; groups 2/3
  have exactly 456 backfilled edges at weight 0.25 and identical weight sums
  (`53,977,642.0`).  Group1 has 113,130 edges; groups 2/3 have 113,586.
- #1197: candidate `TIGER_2018_fulldiff_rq` reads the original graph directly
  (115,364 edges, 9,913 nonzero nodes); no motif filter.  Its 45-test receipt
  and model identity pass.
- No training, evaluation, Stage 2/3/4, R2, replay or rerank was run.
