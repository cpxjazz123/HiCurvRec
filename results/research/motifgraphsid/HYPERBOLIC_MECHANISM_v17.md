# MotifGraphSID v17 Canonical Additive Disentangled Hyperbolic Target

## Base
- Same v16 additive disentangled hyperbolic ranking teacher: `u_i = exp(s_i) * (z_i + r_i)`, initialized `s_i=0, r_i=0` at frozen v3 unit directions; learned with self-excluded negative Lorentz full-catalog next-item ranking.
- v17 changes only export scale: apply canonical mean-radius scaling of valid origin tangent vectors to mean norm 1.0 (v3 target unit scale), preserving additive target rank/directions. Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v17_hyperbolic_rq`; model/config/losses/Stage3 protocol unchanged except target/mechanism label.

## Mechanism
- Events/catalog identical to v16 (24772 events, 38 dropped, catalog 9885 valid items).
- Optimize residual `r_i` (n×32) and log-radius `s_i` (n) jointly with AdamW lr 1e-3, weight decay 0.1, 500 epochs, batch 2048, seed 42; loss = full-catalog cross-entropy on negative Lorentz distance with self logits masked to `-1e9`.
- Export origin tangent `u_i = exp(s_i)(z_i + r_i)` (invalid zero), then `canonicalize_tangent_coords` scales valid vectors by `0.13477735` so mean valid radius `7.419644 → 1.000000`; directions/cos geometry/effective rank unchanged. Linear RQ-VAE readout via Huber unchanged.

## Frozen target
- path: `results/research/motifgraphsid/motifgraphsid_target_v17_hyperbolic.npz`
- target sha256: `00cbab770724b765498f1d1623532b0301b175209519e6aab74589b08abb947d`
- content digest: `b4279d7742ca20124b9db2ef33eee6b976f9e8294b24e437d0bd1b1364de304d`
- base v3 sha256: `5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3`
- base v3 digest: `7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1`
- coverage: 9885/9922 (99.627%)
- ranking: identical deterministic teacher to v16: initial 9.027916 -> final 5.758650; training top10 0.37928; outer-validation top10 0.10777 (top5 0.08300, top1 0.03344).
- parameters/geometry: residual norm mean 2.2172, p95 3.7361, max 3.9870; log_radius mean 0.9587, std 0.4476, max 2.1896; canonical scale 0.13477735; post-scale norm mean 1.0, median 0.7931, p5 0.5530, p95 1.7328, min 0.2140, max 2.0341; effective rank 18.25; top1 variance 0.1442; mean pairwise cos 0.0451; pairwise hyperbolic distance mean 1.177, median 1.006, p95 2.039.

## Tests
- TDD red test `test_frozen_v17_additive_disentangled_canonical_target_loads_with_canonical_geometry` initially failed because v16 target mean norm 7.4196 != 1.0; after v17 builder full v17 suite passed. One formal Stage2/Stage3 run; no seed rerun or ablation.
