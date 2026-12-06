# Issue #761 contract — graphm3 v7 balanced kernel (implementation only)

- Start `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; candidate `TIGER_2018_graphm3_geokernel_v7_rq`; `model/*.py` byte-identical.
- No Stage2/SID/Stage3/Stage4 is run by this issue.
- No wedge amplitude lookup; analytic balanced continuous map:
  `z=2(1−(D/q50)²)+0.5(1−mean r²)+0.2Σw(1−r²)`, `f=1.0·z/(1.0+|z|)`, `K=exp(g f)`.
- Continuous across `c=0`; no sign gate, no motif branch, no double-kernel product, no `+1` head.
- Stable SVD `graphcoord.py`/`zero_diag.py` retained; issue572 calibration unchanged.
- Target `7a56959f…`; 7,852 valid; kernel `0.855169–1.123861`, mean `0.990809`, enhanced `47.6058%` / damped `52.3942%`.
