# Issue #647 run log

- INFRA_MODE=FROZEN; Issue body does not authorize infrastructure work.
- Copied framework files from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`; applied the mechanism diff (curvdiff/riccikernel/zero_diag/trainer wiring) and corrected the kernel.
- New candidate: `stage2_RQ-VAE/TIGER_2018_graphwedge_overlapdamp_v2_rq`.
- Target: `results/research/issue647/graphwedge_overlapdamp_v2_coords.npz`, sha256 `652b64970475457c9181321c95e4d2cf8d044ccc0e3fbbd232d78bdad04271b3`.
- Identity: kernel_sph_min 1.033340819109171, kernel_sph_mean 1.1495657029521325, kernel_weight_mean 0.6705477997495537; Jaccard q10/q50/q90/mean = 0/0.010249/0.047170/0.017489.
- Baseline #579: kernel_sph_min 1.034806, kernel_weight_mean 0.671892.

## Stage2 (stage2_6abd195a301040198034b188f81fb585)
- 4 ranks, 1000 epochs, final collision `0.0352751`, SID `results/stage2_RQ-VAE/_runs/stage2_6abd195a301040198034b188f81fb585/TIGER_2018_graphwedge_overlapdamp_v2_rq/result/item_sids.json`.
- Layer metrics: l1_hard_er `20.1473`, l1_pos_prefix_hit `0.127886`, l1_neg_prefix_hit `0.0063476`, l3_collision `0.0351744`, l3_refinement_gain `0.855530 bits`, distinct L2 `6483`, distinct trigrams `9573`.
- Smoke PASS; behavior graph NOT_APPLICABLE.
- Stage3 started `15:45:14`, pid 4151058.
- Stage3 `2,578 / 24,772` R@10 `0.1040691`; gate A PASS.
- Stage4 `audit_20261205T045831Z` PASS; R2 `r2:genrec/347/`.
- Issue #647 commented and closed; commit `f9663b105`.
