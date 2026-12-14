## #1188 repairs complete (Stage-2 only, no training)

- Zero-curvature edges are retained by binary-graph lookup; no
  `eliminate_zeros()` on the Forman matrix and no `KeyError`.
- Added exact F=0 triangle gradient and all-zero-curvature `T64==T0` tests.
- Removed unused `SECOND_ORDER=0.5`; added `test_graphrecip.py` skipif.
- Rebuilt target SHA `2ff0a388...4803f2`, digest `b2e1275e...2ea70dd`.
- Removed the untracked `issue1186/item_sids.json` receipt path.
- Full candidate suite: **80 passed**, exit 0, 48.10s.
- No Stage2/SID/Stage3/Stage4/R2 training or evaluation.
