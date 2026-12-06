## #770 — v9 amplitude fix implementation complete, no training

Diagnosis: stable SVD vs standard SVD is identical here (mean `7.1e-10`), so the recip gap is not SVD geometry. v8 compressed the #729 upper amplitude: q75/max `1.24/1.45` vs `1.42/1.64`.

v9 keeps v8's signed ordering but uses `f=tanh(z)` instead of `z/(1+|z|)`, restoring q75≈`1.38` and max `1.597`. Target `2eb51c61…`, 2,052 valid; kernel `0.626079–1.596720`, mean `1.070624`, enhanced `47.7921%` / damped `52.2079%`.

- `model/*.py` zero diff; stable SVD retained; issue729 calibration unchanged.
- 43 tests passed; 4-rank DDP kernel smoke `DDP_OK world=4 loss=1.63221920 coord=0.00974115`.
- Zero curvature bit-identical to `graphrecip.build_arrays`; crossing-zero continuity `<1e-5`.

No Stage2/SID/Stage3/Stage4 was run. Ready for re-audit.
