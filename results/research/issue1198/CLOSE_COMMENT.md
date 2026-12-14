## #1198 receipt alignment / white-box review complete

- `issue1195` candidate path and 39-test count aligned; host target test now
  uses `@pytest.mark.skipif`; no-host evidence is 38 passed, 1 skipped.
- `issue1193` SHA gate count corrected to 11.
- `issue1194` verifies at current HEAD and with `--historical`; no stale
  `.gitignore` conflict remains.
- `issue1193`–`issue1197` all pass `verify_receipts.py` at the current HEAD.
- #1196 white-box: 456 matched backfill edges, constant weight 0.25,
  group2/3 weight sums identical; train-only held-out behavior.
- #1197 white-box: original graph used directly, 115,364 edges / 9,913 nonzero
  nodes, 45 tests passed.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation, replay or rerank.
