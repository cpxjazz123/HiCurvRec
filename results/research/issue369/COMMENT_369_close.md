## Completed with a valid negative result

- Stage2 formal run `stage2_622dd46d44774a5999d5aa3a43f2a30e` (deterministic KMeans init): collision **0.387321** (<0.40), L1 occupancy 23/256. SID `8f66adfaf84b1ad65c7a81ccb8b917d03e675bf6c6f54441e60f28654a03965c`.
- Stage3 generation `Dec-01-2026_14-02-05` (DDP4, 150 epochs, seed 42, beam 20): `test_R@10 = 0.079525`, `test_R@5 = 0.068545`.
  - vs base_rq 0.084491: paired diff −0.004965, 95% CI [−0.007912, −0.002098]
  - vs beh_rq 0.103585: paired diff −0.024059, 95% CI [−0.027047, −0.020951]
- The mechanism removed the L1 bottleneck (final top-10 L1 15,241 vs 5,537/7,107; beam L1 first loss 4 rows) but collapsed the coarse codebook and lost L2/L3 refinement (`L2|L1` 0.328, `L3|L2` 0.439). Negative result frozen; no tuning per §19g.
- In-test `decode_trace.npz`: 24,772 rows, 0 rank mismatches, actual test beam.
- R2 archive **159** (five pieces: source, SID, checkpoint, recall, decode trace); ledger `results/research/issue139/r2_ledger.json`.
- Evidence: `results/research/issue369/{REPORT.md,VERDICT.md,ANALYSIS_369.json,INFRA_FAULTS.md}`; layer record `results/stage2_RQ-VAE/TIGER_2018_hop2diff_rq/stage2_metrics/8f66adfa....json`.
- Fixes for #370/#371/#372/#374 are in the same commit `ad0bfd903fc9aab1dfd54696dd8d118ddabcc29c` (pushed; local/remote main same SHA).

Closing #369 as COMPLETED with the negative scientific result above.
