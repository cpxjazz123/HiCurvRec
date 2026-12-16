# MotifGraphSID v13 Query-Fixed Candidate-Radial Hyperbolic Target

## Base
- Frozen v3 fused motif directions `z_i` (unit norm, 9885/9922 valid) are the fixed item directions; v3 target sha/digest are verified by the builder.
- v13 is v12's canonical mean-radius readout target with an asymmetric hyperbolic ranking teacher: query tangent is the fixed unit v3 direction (no learned query radius), candidate tangent is learned-radial `rho_candidate z_candidate`. The candidate tree is `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v13_hyperbolic_rq`; trainer wiring, RQ-VAE model, losses, config, and Stage3 protocol are unchanged except target/mechanism label.

## Mechanism
- Training/validation events from train.parquet/valid.parquet last rows; candidate catalog is the 9885 valid items; 38 invalid events dropped.
- For candidate `j`, tangent `u_j = exp(s_j) z_j` with one learned log-radius `s_j` initialized 0 (`rho_j = 1`); query tangent is fixed unit `z_anchor`. Logit `-d_L(exp_0(z_anchor), exp_0(rho_candidate z_candidate))`; self candidates masked to `-1e9`. Full-catalog cross-entropy, AdamW lr 1e-3, weight decay 0.1, 500 epochs, batch 2048, seed 42.
- Export origin tangent `u_j = rho_j z_j`, invalid rows zero, then apply `canonicalize_tangent_coords` (uniform scale to mean valid radius 1.0, matching v3 target unit scale; directions/effective rank unchanged). Linear RQ-VAE readout on cumulative hard-quantized vector via Huber loss unchanged.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v13_hyperbolic.npz`
- target sha256: `d9f1879009aafea943ffecd5dfcee2248a16d2e69186b963af1ee847d87b6f00`
- content digest: `f30ab3e7f113c49e11a6724f21b33a7c2ac98dfa8d0b161f40d416fc3027fa37`
- base v3 sha256: `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`
- base v3 digest: `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922 (99.627%)
- ranking: initial loss 9.042148 -> final 8.172489; training top10 0.09586; outer-validation top10 0.07980 (lower than v12's 0.0830).
- radii: log_radius mean 1.171, min -1.590, max 2.119; tangent norm mean 4.1007, max 8.3206; canonical scale 0.243864 -> mean norm 1.0.
- canonical geometry: norms median 0.700, p5 0.282, p95 2.025, min 0.0497, max 2.029; effective rank 25.69; top1 variance 0.0699; mean pairwise cos 0.0769; pairwise distance mean 1.077, median 0.741, p95 2.239.

## Tests
- TDD red then green for `candidate_radial_hyperbolic_logits` (self-mask + log-radius gradient) and `train_hyperbolic_candidate_radial` (loss decrease, coords export, model identity).
- Full v13 test suite run after hash binding; formal Stage2/Stage3 once each, no seed rerun or ablation.
