# MotifGraphSID v15 Disentangled Natural-Scale Hyperbolic Target

## Base
- Same frozen v3 unit directions and v14 disentangled hyperbolic ranking teacher (`u_i = exp(s_i) * normalize(z_i + r_i)`, initialized at v3 with `s_i=0, r_i=0`).
- v15 changes only the export scale: no canonical mean-radius rescaling; the learned origin tangent coordinates `u_i` are written directly as the fixed RQ-VAE readout target. Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v15_hyperbolic_rq`; trainer/model/config/losses/Stage3 protocol unchanged except target/mechanism label.

## Mechanism
- Training/validation event construction identical to v14 (24772 events, 38 dropped, catalog 9885 valid items).
- Full-catalog next-item cross-entropy with negative Lorentz distance on `exp_0(u_anchor), exp_0(u_candidate)`, self logits masked to `-1e9`; optimize residual `r_i` and log_radius `s_i` jointly: AdamW lr 1e-3, weight decay 0.1, 500 epochs, batch 2048, seed 42.
- Export `u_i = rho_i * normalize(z_i + r_i)` (invalid zero) at its natural learned scale; mean valid norm 6.348553, min 1.187329, p5 3.518335, median 5.141697, p95 10.652989, max 14.519278; effective rank 8.474472; top1 variance 0.2875; mean pairwise cos 0.00631. No canonical tangent scaling.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v15_hyperbolic.npz`
- target sha256: `5d3a62432b3aa9a81968905508be2ccce6ac37fc99aec5909e13462de4f3f977`
- content digest: `430bfcc5a91391390a1763bdeab3e8692974d99e2c82b8d0db1c4424838f42c6`
- base v3 sha256: `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`
- base v3 digest: `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922 (99.627%)
- ranking: initial 9.034985 -> final 5.714293; training top10 0.42282; outer-validation top10 0.09873 (identical ranking to v14 because scale is export-only).

## Tests
- TDD red test `test_frozen_v15_disentangled_natural_scale_target_loads_without_canonical_rescale` initially failed because v14 canonical target had mean norm 1.0; after v15 builder, full v15 suite run. One formal Stage2/Stage3 run; no seed rerun or ablation.
