# Issue #574 run log — RankGatedRicciRQ

- wedge v2 tests: `46 passed`; graphm3 v2 tests: `52 passed`.
- DDP smokes passed on both trees.
- wedge target: `rankricci_coords.npz` SHA `3f6c1277...f6a5ff`;
  `g_rank=0.4540206585`, `c_eff=[-0.2894,+0.5650,+0.6002,+0.5858]`.
- graphm3 target: `graphm3_rankricci_coords.npz` SHA `1030b53f...cd2ac7`;
  `g_rank=0`, `c_eff=0`, kernel weights all exactly 1.
- Gate A Stage2 `stage2_611d1...`, Stage3 hits `2,489`, Stage4 PASS, R2 264.
- Gate B Stage2 `stage2_ba69c...`, Stage3 hits `2,285`, Stage4 PASS, R2 265.
- No retry, seed, ablation, or reference retraining.
