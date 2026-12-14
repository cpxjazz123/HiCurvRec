# Issue #1200 report: formula, construction isolation, matrix-weight tests

## Fixed

- Balanced Forman formula now exactly matches `results/research/issue1196/balanced_forman.py`:
  `F=2/du+2/dv-2 +(2/q)*(s1+s2-1)+(1/p)*s1`, `p=min(du,dv)`, `q=max(du,dv)`;
  `min degree <=1` gives 0. Exact tests: C4=0, triangle=0.5, bridge=-4/3.
- Construction uses train rows before each user's last two rows and excludes all
  evaluation transition keys; support and evaluation global edge keys are
  disjoint; deterministic row order is used as the tie-breaker.
- Host: construction 73,083 edges; support edges present 2,104; evaluation keys
  excluded 21,671; k=9 positive-support low-curvature backfills.
- Tests assert actual sparse weights of group2/group3 added edges, not only the
  `weights_group*` metadata.
- `IMPLEMENTATION.md`, #1196 receipts and #1197 close comment synchronized;
  source/test files added to #1196 and #1199 manifests.

## Verification

- #1196: **51 passed in 7.36s**; no-host **48 passed, 3 skipped in 8.89s**
- #1197: **45 passed in 34.22s**; no-host **44 passed, 1 skipped in 9.17s**
- #1193-#1197 receipts pass current and `--historical`.
- No training, Stage2/3/4, SID export, evaluation or replay.
