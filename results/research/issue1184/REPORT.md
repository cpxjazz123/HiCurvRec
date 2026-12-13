# Issue #1184 report: receipt alignment and negative SHA tests (no training)

- `issue1181`-`issue1183` STATUS/REPORT/RUN_LOG and `.txt` logs all report:
  **97 passed / 18.34s** full, **22 passed / 17.92s** targeted,
  **4 passed / 0.13s** receipt.
- `issue1180/STATUS.json` now truthfully records the historical 1,000-epoch
  Stage-2 run: `training=true`, `stage2=true`; metrics are unchanged.
- Negative binding tests added: missing git metadata and a corrupted
  `git show` source snapshot both raise `RuntimeError`.
- No Stage2/SID/Stage3/Stage4/R2 training or evaluation was run.
