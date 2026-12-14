## #1189 repairs complete (Stage-2 only, no training)

- Removed `build_target(curvature=...)`; only the internal Forman formula can
  produce `T64`.
- Removed unused `SECOND_ORDER`; target hash/digest unchanged and verified.
- Real C5 and K4 full-path zero-flow tests added; asymmetric F=0 triangle
  gradient retained.
- #1188/#1189 receipts/logs unified at **75 passed / 62.90s**.
- No Stage2/SID/Stage3/Stage4/R2 training or evaluation.
