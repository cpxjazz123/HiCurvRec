# Issue #1043 — U3b centred TR-CBT

## Fix
`#1042` used `log s_k = clip(kappa*gamma*d_k, ±L_MAX)`. On m3/ffl all four blocks
saturated to `e^{0.15}`, so the "block temperature" was a uniform 16.18% target scaling.

U3b removes the uniform component before the clip:
`d_k = c_k/(||c||+EPS)`, `d_centered = d - mean(d)`,
`log s_k = alpha * clip(kappa*gamma*d_centered, -L_MAX, L_MAX)`.

`alpha` is one shared projection factor in (0,1] (bisection) that enforces the hard
region `orthogonal Procrustes <= 0.15` **and** `raw delta <= 0.15`; it is 1 whenever the
unprojected scales already satisfy both. It introduces no per-block constant; only
`L_MAX=0.15` enters. `c=0`/`gamma=0` still returns the frozen arrays bitwise.

Acceptance now uses orthogonal-only Procrustes (no free global scale) plus raw delta;
full Procrustes is reported only as a secondary number.

## Targets
| motif | kappa | log s_k | distinct | orth Procrustes | raw delta | sum log s | alpha |
|---|---:|---|---:|---:|---:|---:|---:|
| m3 | 0.5063 | 0.04193, 0.01799, 0.00202, -0.06195 | 4 | 0.037987 | 0.037999 | 0.0000 | 1.00000 |
| ffl | 0.4935 | 0.06696, -0.04688, 0.06785, -0.08793 | 4 | 0.068727 | 0.068753 | -0.0000 | 1.00000 |
| wedge | 0.5367 | -0.15000, 0.10185, 0.11980, 0.11245 | 4 | 0.123274 | 0.123755 | 0.1841 | 1.00000 |
| m4 | 0.3780 | -0.11073, 0.04376, -0.10514, 0.15000 | 4 | 0.110810 | 0.110835 | -0.0221 | 1.00000 |
| recip | 0.6005 | -0.14903, -0.14903, 0.14903, 0.14903 | 2 | 0.149851 | 0.150000 | 0.0000 | 0.99356 |

m3/ffl no longer have four identical scales (4 and 4 distinct). wedge keeps a non-zero
`sum_log_s = 0.1841` because only its negative block clips; the residual is reported,
not hidden. All orthogonal residuals and raw deltas are <= 0.15.

## Wiring and verification
- Same five trees; `trcbt.py` SHA-256 `67d1b31229903328c6a1c59533c856ac8f00bda292d8f109c55b40c8bf318256` in all five.
- Outputs moved to `results/research/issue1043/`; trainers point there; `GraphTarget`
  loads and recomputes all five targets; `model/*.py` 20/20 unchanged.
- tests: m3 52, ffl 47, wedge 47, m4 49, recip 46 passed.
- 1-step CPU/CUDA loads the new target and reaches 10 optimizer steps with graph loss > 0;
  DDP gloo 4-rank and CUDA smokes PASS.
- No Stage2/SID/Stage3/Stage4 or formal run.
