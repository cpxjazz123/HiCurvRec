# Issue #1179 run log

- **Mode:** FROZEN; issue-authorized export-check integration.
- **Fixed:** plain-model export bypass, full skipif dependency checks, phantom
  issue1177 `.log` receipt paths.
- **Tests:** `85 passed in 112.81s`, exit 0 (`pytest_full.txt`).
- **Not run:** Stage2, SID export, Stage3, Stage4, R2, training, evaluation,
  rerank or postprocess.
