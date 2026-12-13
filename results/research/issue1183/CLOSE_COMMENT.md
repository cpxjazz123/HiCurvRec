## #1183 cleanup closeout

- Removed every phantom `.log` path from issue1180/1181/1182 receipts; all
  listed paths exist and are tracked, and test evidence is `.txt`.
- Unified the canonical logs and counts: full `97 passed in 52.10s`, targeted
  `22 passed in 16.99s`, receipt `4 passed in 0.20s`.
- Bound the frozen workspace to the actual git commit: source digest, git SHA,
  run id and snapshot file hashes are checked fail-closed; the candidate test
  compares the five mechanism source files with `git show HEAD`.
- No training, Stage2 launch, Stage3/4/R2, replay, rerank or postprocess.
