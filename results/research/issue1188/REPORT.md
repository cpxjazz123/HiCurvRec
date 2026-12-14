# Issue #1188 report: zero-curvature edges and v64 receipt cleanup (no training)

- `v64_target.py` no longer calls `eliminate_zeros()` on the Forman matrix;
  gradient lookup uses the binary graph edge set with default `0.0`, so a
  genuine `F_ij = 0` edge is neither dropped nor a `KeyError`.
- Removed the unused `SECOND_ORDER=0.5` mechanism metadata (target contract
  keeps the required `second_order=0.0` payload field).
- Added tests: a triangle containing an `F=0` edge has the exact center-edge
  gradient, and an all-zero-curvature triangle returns `T64 == T0` bitwise.
- Added host-asset `skipif` to `test_graphrecip.py`.
- Target rebuilt: SHA-256 `2ff0a388...4803f2`, digest
  `b2e1275e...2ea70dd`.
- Removed the untracked `issue1186/item_sids.json` from its receipt lists.

## Verification

- Full v64 candidate suite: **80 passed**, exit 0, 48.10s.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation or replay.
