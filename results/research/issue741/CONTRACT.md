# Issue #741 contract — graphwedge K_geo

- Start: `graphcoord/TIGER_2018_graphwedge_rq`; candidate `TIGER_2018_graphwedge_geokernel_rq`; `model/*.py` byte-identical.
- Calibration issue572: `c=[-0.318715,+0.622218,+0.660948,+0.645086]`, `g=0.405094` zero-curvature.
- `K_geo=exp(g·1.0·tanh(S_global+0.2·S_local))`; `S_global=1-(D_full/Q50(D_full))²`; `S_local=Σ(|c_k|/Σ|c|)(1-(d_k/Q50(d_k))²)`; unsigned weights, no motif branch.
- Target `results/research/issue741/graphwedge_geokernel_coords.npz`; valid 9,913; kernel `0.667054–1.388690`, mean `0.966964`, enhanced 49.131% / damped 50.869%.
- Stage2 four ranks/1000; Stage3 150/beam20; threshold `>2,451`.
