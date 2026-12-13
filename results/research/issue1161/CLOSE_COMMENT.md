Issue #1161 implementation complete without training.

- `TIGER_2018_graphrecip_v61_l3diff_rq` implements F_orth degree-stratum
  residual Forman curvature, closed-form weights, normalized Laplacian,
  `t=1/lambda_max(L(0))`, Chebyshev `K=64`/`1e-10`, and
  `T_kappa=T0+(H_t(kappa)-H_t(0))T0`.
- Reciprocal graph: 3,578 edges, largest component 1,456; degree gate
  `|rho|=0.294040 <= 0.3`; `eta=0.7120894225`; target identity records
  `T0_sha256=bc09e02f...` and `T_kappa_sha256=befa200b...`.
- Frozen L1/L2 wiring and G1 `g1_check.py` integration are implemented;
  `model/*.py` 4/4 is byte-identical to baseline.
- Candidate tests: **76 passed**.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank, or tuning was run.
