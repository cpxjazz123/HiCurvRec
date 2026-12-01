## Final four-card Stage3 — R@10 0.101728, R2 164

- Generation `Dec-01-2026_16-28-25`: 150 epochs, seed 42, four ranks, batch 1024/rank, global 4096.
- `test_R@10 = 0.1017277571451639`, `test_R@5 = 0.08404650411755207`, `test_ndcg@10 = 0.07584299480691363`, n=24,772.
- Trace: actual test beam, `rank_mismatches = 0`. R2 **164** has all five pieces.
- Stage2 `stage2_6e43a121a25f4766bbd3024a924c4309`: SID `c30dcaa5…`, collision 0.036989, occupancy 247/256/256, max 231/209/97; both head sidecars reload-verified (`HEADS_VERIFY.json` PASS).
- Comparison: GraphCoord 0.102939, beh 0.103585, base 0.084491, hop2diff 0.079525. The intermediate L1/L2 target did **not** improve over GraphCoord (Δ = -0.00121); it is above base/hop2diff and below beh. The implementation acceptance passes; the hypothesized L2 recovery is not supported by this run. This is recorded as a negative result, not tuned post hoc.

Evidence: `results/research/issue382/VERDICT.md`, `ANALYSIS_382.json`, `MODULE_CHECKS.json`, `HEADS_VERIFY.json`, `results/research/issue139/r2_ledger.json`.
