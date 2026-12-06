# Issue #765 contract — graphrecip v7 implementation only

- Start `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq`; candidate `TIGER_2018_graphrecip_geokernel_v7_rq`; `model/*.py` byte-identical.
- No Stage2/SID/Stage3/Stage4 is run by this issue.
- Reuses the frozen #761 balanced continuous map unchanged: `z=2(1−(D/q50)²)+0.5(1−mean r²)+0.2Σw(1−r²)`, `f=z/(1+|z|)`, `K=exp(g f)`.
- Only the reciprocal motif (`graphrecip.reciprocal_adjacency`) and issue729 mixed-sign calibration are substituted.
- Calibration: `results/research/issue729/motif_recip_mixed_coords.npz`; `c=[−0.994333,−0.994150,+0.497443,+0.185471]`, `g=0.468278`.
- Target `99ff7b9f…`; 2,052 valid; kernel `0.650967–1.405704`, mean `0.947582`, enhanced `41.3918%` / damped `58.6082%`.
- Stable SVD `graphcoord.py`/`zero_diag.py` retained; no Jaccard/graph curvature, no binary sign gate, no double-kernel product, no `+1` head.
