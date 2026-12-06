# Issue #744 contract — K_geo v2 on graphwedge

- Start `graphcoord/TIGER_2018_graphwedge_rq`; candidate `TIGER_2018_graphwedge_geokernel_v2_rq`; `model/*.py` byte-identical.
- Scale-normalized vector: `r_k=d_k/Q50(d_k)`; `S_global=1-mean(r_k²)`; `S_local=Σw_k(1-r_k²)`, `w_k=|c_k|/Σ|c|`.
- Asymmetric smooth map: `z=S_global+0.2·S_local`; `f=tanh(z)·(2.5−1.5·tanh(4z))`; `K=exp(g·1.0·f)`, with `g=0.405094`, `c=[-0.318715,+0.622218,+0.660948,+0.645086]`.
- This is `alpha_enh=1`, `alpha_decay=4`, continuous at `z=0`, `K(0)=1`.
- Target SHA `a1241476…`; valid 9,913; kernel `0.198281–1.392500`, mean `0.766808`, enhanced 35.966% / damped 64.034%.
- Stage2 four ranks/1000; Stage3 150/beam20; threshold `>2,478`, reference #579 2,610.
