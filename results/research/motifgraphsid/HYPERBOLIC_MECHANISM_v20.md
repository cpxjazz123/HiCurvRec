# MotifGraphSID v20 Full-Support Radial-Base Additive Hyperbolic Target

## Base
- Frozen v3 unit motif-fused directions `z_i` (9885/9922 valid); v3 target hash/digest verified by builder.
- v20 restores v18's radial-base additive natural-scale export: ranking tangent `u_i = exp(s_i) * z_i + r_i` (logged radial depth scales motif base only, additive residual), initialized `s_i=0, r_i=0` at v3, self-excluded negative Lorentz full-catalog next-item ranking; export origin tangent coords at natural scale (no canonical rescaling). Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v20_hyperbolic_rq`; model/config/losses/Stage3 protocol unchanged except target/mechanism label.

## Full support alignment with v6
- Unlike v18 (catalog restricted to 9885 valid items, 38 target-invalid events dropped), v20 constructs the candidate catalog as the full observed interaction set from training (`9913` items, matching v6 `catalog_size`), and keeps all `24772` training events. The 28 items with zero v3 base coordinates participate as catalog candidates with a learned residual (zero base direction plus residual); their exported rows remain zero because readout is valid-only, matching v6's target convention.
- Objective full-catalog cross-entropy with negative Lorentz distance on `exp_0(u_anchor), exp_0(u_candidate)`, self logits masked `-1e9`; optimize `r_i` (n×32) and `s_i` (n) jointly with AdamW lr 1e-3, weight decay 0.1, 500 epochs, batch 2048, seed 42. No new hyperparameters and no tuning; this only aligns training support with v6/v3 semantics.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v20_hyperbolic.npz`
- target sha256: `33d8a69aa0d8e7f073c9bea1e5d93e3d6a2701ac9f7fe7d04bbf711f8acffd11`
- content digest: `86bccd8ce4f56021aefbd932a1c6b7d949fd46ce0cf304c63ae384261c64b6d6`
- base v3 sha256: `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`
- base v3 digest: `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922 (99.627%); events 24772, dropped_events 0, catalog 9913.
- ranking: initial 9.030753 -> final 6.244393; training top10 0.34789; outer-validation top10 0.09293 (top5 0.07481, top1 0.03042), close to v6 (0.09253) and lower than v18's 9885-catalog value.
- parameters/geometry: residual norm mean 3.7857, p95 5.6325, max 7.0874; log_radius mean 0.5275, std 0.5013, min -0.6647, max 1.7822; natural tangent norm mean 5.0360, median 4.3314, p5 3.0465, p95 10.3229, min 1.0337, max 10.4854; effective rank 20.02; top1 variance 0.1264; mean pairwise cos 0.0538; pairwise hyperbolic distance mean 7.384, median 6.928, p95 13.441.

## Tests
- TDD red test `test_frozen_v20_full_support_target_loads_at_natural_scale` initially failed `assert 9885 == 9913` on the v18 target; after rebuild it verifies catalog_size 9913, event_count 24772, coverage 9885/9922, natural scale, invalid zeros, curvature 1.0. Full v20 suite run after hash binding. One formal Stage2/Stage3 run; no seed rerun or ablation.
