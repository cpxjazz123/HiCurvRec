# Issue #767 contract — graphrecip v8 signed-curvature kernel (implementation only)

- Start `graphcoord/TIGER_2018_graphrecip_rq`; candidate `TIGER_2018_graphrecip_geokernel_v8_rq`; `model/*.py` byte-identical.
- No Stage2/SID/Stage3/Stage4 is run by this issue.
- Unified signed-curvature formula:
  `r_k=d_k/σ_k`, `z = Σ_k (c_k/Σ|c|)(1−r_k²) + 0.5(1−mean r_k²)`, `f=z/(1+|z|)`, `K=exp(g f)`.
- Signed `c_k` weights replace v7's `|c_k|`, fixing the recip anti-correlation; for all-positive motifs the same map gives near enhancement and far decay.
- Continuous across `c=0`; no binary sign gate, no motif branch, no double-kernel product, no `+1` head.
- Stable SVD retained; issue729 mixed calibration (`c=[−0.994333,−0.994150,+0.497443,+0.185471]`, `g=0.468278`).
- Target `6ab2305a…`; 2,052 valid; kernel `0.658724–1.453885`, mean `1.040317`, enhanced `47.7921%` / damped `52.2079%`.
