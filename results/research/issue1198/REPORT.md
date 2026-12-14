# Issue #1198 report: receipt alignment and white-box audit (no training)

## Fixed

- `#1195`: STATUS candidate corrected to `TIGER_2018_graphm4_cycleweight_rq`;
  full log/STATUS/close comment aligned to **39 passed in 6.87s** and no-host
  **38 passed, 1 skipped in 7.49s**; host-graph test now uses
  `@pytest.mark.skipif`.
- `#1193`: `sha_gate_tests.passed` corrected from 13 to **11** to match
  `pytest_sha_gates.txt` (**11 passed in 1.02s**).
- `#1194`: `.gitignore` moved out of the current file hashes into the
  `historical` snapshot at commit `bf348fc7c` with SHA-256
  `8771a835...`; both current-HEAD and `--historical` verification pass.
- `#1195`: refreshed the changed target-stats/test-log hashes.
- `#1197`: refreshed the `.gitignore` hash after later issue additions.
- `#1196`: receipt re-verified unchanged.

## Verification

All five receipts pass both modes:

```
current:    issue1193..issue1197 OK
historical: issue1193..issue1197 OK
```

`receipts_current.txt` and `receipts_historical.txt` contain the verifier output.
No training, Stage2/3/4, SID export, evaluation or replay was run.
