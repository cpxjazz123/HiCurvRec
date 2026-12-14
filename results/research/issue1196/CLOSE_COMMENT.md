Issue #1196 implemented and verified without training.

- Original-graph Balanced Forman curvature computed before motif filtering; training-only final-row next-purchase support used for held-out validation.
- Group 1: #1195 base graph; group 2: 256 behavior-supported filtered edges; group 3: 256 low-curvature + behavior-supported edges. Groups 2/3 have identical backfill count and uniform weight distribution.
- Host: 113,130 base edges, 2,234 filtered, 565 low-curvature, k=256; group 3 target SHA-256 `d64134885b...`, digest `95698e86...`.
- Offline held-out coordinate diagnostics: group 1/2/3 R@10 0.02708/0.02640/0.02636, mean rank 4.993/5.158/4.968 (not Stage3).
- Tests: **44 passed in 7.32s**, including bridge vs dense curvature, train-only support, exact matching, symmetry and hashes.
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay; no val/test reads.
