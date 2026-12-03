# Issue #591 run log
`FROZEN`. Inputs: `results/stage0_build_parquet_2018/train.parquet`, `assets/behavior_graph_2018/`,
calibration `results/research/issue378/graph_coords.npz`. Targets:
`graphwedge_compscaledricci_coords.npz` sha256 `3e7bba829b9c273868c12823e95c50b8d211b86e773ffad6b70020dec56dc86c`,
`graphm3_compscaledricci_coords.npz` sha256 `90ba9d954271575f2a5ff17ff5010c4b27aacb4e8d1c5fd893bc4eb961042e18`.
Tests: wedge 47 passed/1 skipped; m3 54 passed. DDP gloo both `DDP_OK world=4`.
Stage2 A `stage2_1fbb27720a28438cbafe3dee6985f37b`, collision 0.036686, target identity recorded.
Stage3 A generation `Dec-04-2026_08-42-46`, hits 2504, R@10 0.1010818666236073, ?门 A PASS (+23 vs 2481).
Stage4 A PASS, archive `r2:genrec/286/`.
Stage2 B `stage2_0b0e34120cb74b05ba4af6af670557fb`, collision 0.070651, quant_error 0.0618, effective_rank 4.28.
Stage3 B generation `Dec-04-2026_08-58-31`, hits 2357, R@10 0.09514774745680607, ?门 B FAIL (−111).
Stage4 B PASS, archive `r2:genrec/288/`.  Decomposition A 12450/7669/1366/205; B 11902/8475/1182/333.
H1 REFUTED; H2 SUPPORTED; verdict in `VERDICT.md`.
