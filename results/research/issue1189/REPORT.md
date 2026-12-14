# Issue #1189 report: remove v64 curvature bypass and align receipts (no training)

- `build_target` no longer accepts a `curvature=` override; it always computes
  `F_ij = 4 - d_i - d_j + 3T_ij` internally, so identity and computation agree.
- Removed the unused `SECOND_ORDER` mechanism constant; the target contract
  keeps the required `second_order=0.0` payload field.
- New tests exercise the full `build_target` path on a real C5 cycle
  (zero flow) and K4 equicurvature triangles (`T64 == T0` bitwise), plus the
  existing asymmetric F=0 edge gradient truth.
- #1188/#1189 logs and receipts now agree with the final full suite:
  **75 passed / 62.90s**.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation or replay.
