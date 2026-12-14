# Issue #1201 report

## Fixed

- `build_issue1196.py` now passes `excluded_slice_edges(support, evaluation)` to
  `construction_graph`; the helper rejects overlapping slices and returns their
  union.  The builder fails if either support or evaluation intersects the
  construction edge set.
- Host artifacts rebuilt: construction 70,979 edges, support overlap 0,
  evaluation overlap 0, evaluation keys excluded 21,671; base 64,386 edges,
  filtered 6,593, low-curvature 2,116, `k=0`.
- Groups 1/2/3 are all 64,386 edges; target SHA-256
  `d4e594456cd8aed80b516a5e44fd030665add276d5a00391bc5b4d0e423973d0`.
- #1196/#1200 report durations are aligned with stored logs; #1197 remains
  8.93s.

## Verification

- candidate full: **51 passed in 6.81s**
- reference: **6 passed in 1.69s**
- no-host candidate: **48 passed, 3 skipped in 7.32s**
- support/evaluation construction intersections: 0 / 0
- `model/*.py`: 4/4 byte-identical; codebooks 256/256/256.
- No Stage2/SID/Stage3/Stage4/R2/training/Stage3 evaluation/replay.
