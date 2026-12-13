## Issue #1161 complete

- `TIGER_2018_graphrecip_v61_l3diff_rq` implemented with pure Stage-2 L3 curvature-diffusion target; no selection-distance term, native Sinkhorn unchanged.
- Frozen Phase-1 L1/L2 wiring and G1 double-freeze export assertion added; `model/*.py` 4/4 byte-identical.
- Zero flow: `eta=0`, all `kappa=0`, constant `kappa` -> `T_kappa=T0` array-equal; tests covered.
- Actual target: 9,922 items / 2,052 valid; `eta=.294649`, `degree_rho=.263709 <= .3`, `t=.659005`; T0/T_kappa SHA and digest recorded.
- `pytest .../tests`: **74 passed**, including 1,456-node Chebyshev vs `expm <=1e-10`.
- No Stage2/SID/Stage3/Stage4/R2, no rerun/rerank/tuning.
