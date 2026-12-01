# Curvature-gain search

Goal: find a curvature-based Stage2 method whose Stage3 Recall@10 exceeds GraphCoord
(R2 163, 0.10293880187308252) under the frozen 2018 protocol.

| variant | curvature use | Stage3 R@10 | R2 |
|---|---|---:|---:|
| GraphCoord reference | none | 0.102938802 | 163 |
| GraphHyp fixed -1 | fixed hyperbolic readout | 0.102535120 | 169 |
| induced role | role targets | 0.091716454 | 168 |
| curvature head | 2-d curvature head | 0.088729210 | 170 |
| curvature reweight | per-item Huber weight | 0.099467140 | 171 |
| target scale (two-sided) | `1-0.5tanh(c)` on coords | 0.096560633 | 180 |
| target scale (one-sided) | `1+0.5relu(-tanh(c))` | 0.100880026 | 179 |
| edge target exp(-kappa) | `w exp(-kappa)` | 0.101445180 | 173 |
| edge target exp(+kappa) | `w exp(+kappa)` | 0.101727757 | 175 |
| fused target | coord + curvature-weighted coords | 0.098780882 | 177 |
| latent curvature bias | learned 2->32 projection | 0.085943808 | 176 |
| curvature L3 Sinkhorn | per-item temperature at export | 0.099305668 | 178 |
| **linear edge target** | **`w (1 + 0.1 kappa_e)`** | **0.103140643** | **174** |

## Winner

`TIGER_2018_graphclin_rq` builds the diffusion-coordinate target on the training graph with
edge weights `w_e (1 + 0.1 kappa_e)`, where `kappa_e` is the truncated Ollivier-Ricci edge
curvature. All other GraphCoord components are unchanged: 32-d target, single linear readout,
hard STE, Sinkhorn assignment, 0.02 ramp, 1000 epochs, seed 42, global batch 4096, four cards.

- target `b5331b5443186610e26071c9ccb11621779b0c217437b9b028877b482a3f0911`
- Stage2 run `stage2_289e3e0066e74382b4340b399f05d6cb`; collision 0.033965
- SID `d2c2deb34848c73051c3c2c05ff5825eda7ee6664df63dc7d0873ebb7e619673`
- Stage3 `Dec-01-2026_22-56-09`: R@10 0.10314064266106895, R@5 0.08279509123203617
- decode trace 24,772 rows, 0 rank mismatches; R2 `genrec/174/`

**Gain:** +0.0002018408 absolute (+0.20% relative) over GraphCoord. It is a single frozen run
per policy; the margin is small and should be reported as a measured positive, not a proven
stable effect. No seed/tuning repetition was performed.
