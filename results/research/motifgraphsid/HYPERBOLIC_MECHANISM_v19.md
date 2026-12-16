# MotifGraphSID v19 Decoupled Radial-Base Additive Hyperbolic Target

## Base
- Frozen v3 unit motif-fused directions `z_i` (9885/9922 valid); v3 target hash/digest verified by builder.
- v19 keeps the v18 hyperbolic ranking teacher: tangent `u_i = exp(s_i) z_i + r_i` (radial depth scales motif base only, additive angular residual), initialized `s_i=0, r_i=0` at v3, trained by self-excluded negative Lorentz full-catalog next-item ranking.
- v19 decouples the RQ-VAE readout geometry from the ranking geometry: after training, export the pure additive v6-form origin tangent `v_i = z_i + r_i` (natural scale, no radial factor, no canonical rescaling). Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v19_hyperbolic_rq`; model/config/losses/Stage3 protocol unchanged except target/mechanism label.

## Mechanism
- Training/validation events and catalog identical to v18 (24772 events, 38 dropped, catalog 9885 valid items); objective full-catalog cross-entropy with negative Lorentz distance on `exp_0(u_anchor), exp_0(u_candidate)`, self logits masked `-1e9`; optimize `r_i` (n×32) and `s_i` (n) jointly with AdamW lr 1e-3, weight decay 0.1, 500 epochs, batch 2048, seed 42. No new hyperparameters.
- Export `v_i = z_i + r_i` (invalid zero) at natural scale; linear RQ-VAE readout via Huber unchanged. Ranking loss/top-k trajectory is exactly identical to v18 (initial 9.027927 -> final 6.199142; training top10 0.36136; outer-validation top10 0.10424), while the readout target discards the learned radial factor exp(s) (mean 1.72 in v18) and keeps the v6 additive geometry.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v19_hyperbolic.npz`
- target sha256: `03f5b84fd2141d33f46a2839d2f680aca6813b4ec239c39d50512b176b493540`
- content digest: `5cd697e78c206c6d3b91103d9d9faf538bb3c42c9383e6fb34a7af38fc4e5a7b`
- base v3 sha256: `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`
- base v3 digest: `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922 (99.627%)
- parameters/geometry: residual norm mean 3.8346, p95 5.6590, max 6.8480; log_radius mean 0.5449, std 0.5035, min -0.5607, max 1.8040; exported `z+r` tangent norm mean 4.3157, median 4.0778, p5 2.7875, p95 6.2906, min 1.1054, max 7.2227; effective rank 17.89; top1 variance 0.1484; mean pairwise cos 0.0429; pairwise hyperbolic distance mean 6.390, median 6.272, p95 9.321.

## Tests
- TDD red test `test_decoupled_export_uses_additive_residual_while_preserving_radial_teacher` initially failed AttributeError; after implementation it confirms identical teacher loss/top10 with v18 radial-base ranking and different exported coords, `export_space="additive_residual"`, and model identity. Full v19 suite run after hash binding. One formal Stage2/Stage3 run; no seed rerun or ablation.
