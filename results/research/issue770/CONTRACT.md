# Issue #770 contract — graphrecip v9 tanh-amplitude kernel (implementation only)

- Start `graphcoord/TIGER_2018_graphrecip_rq`; candidate `TIGER_2018_graphrecip_geokernel_v9_rq`; `model/*.py` byte-identical.
- No Stage2/SID/Stage3/Stage4 is run by this issue.
- Formula: `r_k=d_k/σ_k`, `z=Σ(c_k/Σ|c|)(1−r_k²)+0.5(1−mean r²)`, `f=tanh(z)`, `K=exp(g f)`.
- Only the amplitude map changed from v8's `z/(1+|z|)` to `tanh(z)`; signed ordering and stable SVD are unchanged.
- Continuous, no binary gate, no motif branch, no double-kernel product, no `+1` head.
- issue729 mixed calibration `c=[−0.994333,−0.994150,+0.497443,+0.185471]`, `g=0.468278`.
- Target `2eb51c61…`; 2,052 valid; kernel `0.626079–1.596720`, mean `1.070624`, enhanced `47.7921%` / damped `52.2079%`.
