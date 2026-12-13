Issue #1165 review is complete; the tracker remains OPEN by its own rule.

- v61 is `NEGATIVE_VALID / V61_PREFIX_LEAK`: L1 9,411 < 11,604 and full
  1,636 <= 2,136, despite G1 0/0 and bitwise-frozen L1/L2 columns.
- Run source reconciliation: base `a41d93291b` plus `53abacb83f` (G1 cwd) and
  `0307bf5d16` (unused graph imports); mechanism/model unchanged.
- Formula corrected to signed `w=exp(-eta*kappa)` in `V61_HYPOTHESIS.md/json`.
- `KMeans` = NOT_APPLICABLE (no v61 re-init); `last_collapse_ratio` =
  NOT_AVAILABLE; launcher `compile=true` vs trainer `compile=false` resolved
  from trainer config/test_final.
- v61 and the curvature line are frozen; a future hypothesis must pass
  `NEXT_HYPOTHESIS_GATE.md`, including a token-level explanation of L1 collapse.
- No new Stage2/SID/Stage3/Stage4/R2 training, rerank, replay, or tuning.
