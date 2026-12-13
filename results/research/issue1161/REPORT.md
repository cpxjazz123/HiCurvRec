# Issue #1161 report - v61 L3 curvature-diffusion implementation

## Implemented

- New pure Stage-2 tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v61_l3diff_rq`.
- `v61_l3diff.py`: degree-stratum orthogonal Forman curvature `F_orth`, closed
  `eta=1/mean(|kappa|)`, `w_e=exp(-eta|kappa_e|)`, degree-confound gate
  `|rho(w,d_i+d_j)| <= 0.3`, normalized Laplacian, `t=1/lambda_max(L0)`,
  Chebyshev heat kernel (`K=64`, tol `1e-10`), and
  `T_kappa=T0+(H_t(kappa)-H_t(0))T0`.
- No selection-distance term: native Sinkhorn/cost matrix is untouched.
- `v61_wiring.py`: frozen Phase-1 L1/L2, trainable encoder/L3/decoder; double
  freeze export assertion; `v61_export.py` G1 checker adapter.
- `v61_target.py`: hash-bound target container; actual target built offline.
- `model/*.py` 4/4 byte-identical to the Phase-1 baseline.

## Actual target (no training)

| field | value |
|---|---|
| items / valid | 9,922 / 2,052 |
| T0 SHA-256 | `2d6de484...` |
| T_kappa SHA-256 | `755f0d76...` |
| content digest | `b175b7ac...` |
| eta | `0.294649` |
| degree rho | `0.263709 <= 0.3` |
| t | `0.659005` |
| zero flow | false; test cases true |

## Tests

`pytest .../tests -q`: **74 passed**. Covers F_orth known answer, degree gate,
`eta=0`/all-zero/constant zero flow `array_equal`, 1,456-node Chebyshev vs
`scipy.linalg.expm <=1e-10`, target digest round-trip, double-freeze/G1, and
model 4/4 byte identity.

G1 v60g control: `col1=0`, `col2=7,127`, `pass=false`.

## Boundary

No Stage2/SID/Stage3/Stage4/R2 training or evaluation; no rerank, no tuning.
