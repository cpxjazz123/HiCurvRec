# MotifGraphSID v12 Canonical Radial Hyperbolic Target

## Base
- Frozen v3 fused motif directions `z_i` (unit norm, 9885/9922 valid) are the fixed item directions; v3 target sha/digest are verified by the builder.
- v12 is v11 radial-only hyperbolic ranking plus a deterministic canonical tangent scale on the exported readout target. The candidate tree is `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v12_hyperbolic_rq`; trainer wiring, RQ-VAE model, losses, config, and Stage3 protocol are unchanged except the target and mechanism label.

## Mechanism
- Training/validation events from train.parquet/valid.parquet last rows; candidate catalog is the 9885 valid items; 38 events with invalid target/anchor are dropped.
- Learn one per-item log-radius `rho_i` (initialized 1) over frozen directions `z_i`; hyperbolic coordinate `h_i = exp_0(rho_i z_i)`. Rank next item by negative Lorentz distance `-d_L(h_anchor, h_candidate)` with self exclusion (`-1e9` self logit); full-catalog cross-entropy, AdamW lr 1e-3, weight decay 0.1, 500 epochs, batch 2048, seed 42.
- Export origin tangent vectors `u_i = log_0(h_i) = rho_i z_i`, then apply `canonicalize_tangent_coords`: divide all valid vectors by the mean valid tangent norm so the exported target has mean norm exactly 1.0 (matching v3 target unit scale); invalid rows stay zero. This is a uniform positive scale: directions, cosine geometry, and effective rank are unchanged, while the readout target scale matches v3 instead of drifting with learned radial depth.
- No new hyperparameters are tuned: the canonical mean norm is the v3 target's unit scale (1.0); radial ranking recipe is identical to v11.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v12_hyperbolic.npz`
- target sha256: `e24bba8ff2e0c213f73274415d4ec667730f3adb28d00aa57252251f7e25c7eb`
- content digest: `317c453d96e4f354e803fdd20e66bd41af2811afd80a8d6a091b1a9c498dcd6c`
- base v3 sha256: `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`
- base v3 digest: `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922 (99.627%)
- radial ranking: final loss 8.112518 (from 9.042269); training top10 0.0970; outer-validation top10 0.0830.
- canonical scaling: mean radius 4.129218 -> 1.000000, scale 0.24217658; tangent norms median 0.7027, p5 0.2922, p95 2.0191, min 0.01054, max 2.0362.
- geometry: effective rank 25.68, top1 variance 0.0699, mean pairwise cosine 0.0772; pairwise hyperbolic distance mean 1.079, median 0.749, p95 2.230.

## Tests
- v12 tests first failed on the new canonicalization contract, then passed: `test_canonicalize_tangent_coords_scales_mean_radius_and_preserves_directions`; full v12 suite run after binding hashes.
- Formal Stage2/Stage3 run once each; no seed rerun or ablation.
