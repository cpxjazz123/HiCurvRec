# Receipt

- 48 passed in 6.99s
- exit code: 0
- no-host assets: 45 passed, 3 skipped in 7.42s

## Corrected mechanism evidence

- Construction graph: `train.parquet` rows before each user's last two rows.
- Support: penultimate row; offline recovery: final row, with evaluation edges
  already present in the construction graph removed.
- Positive-support matched backfill: `k=5`; group 1 `68,920` edges; groups 2/3
  `68,925` edges each; uniform weight `1.0`.
- Offline recovery pairs: `17,887 / 17,900 / 17,887`; R@10
  `0.0086655 / 0.0088268 / 0.0086655`.
- No validation/test input; no Stage2/SID/Stage3/Stage4/training/evaluation/replay.
