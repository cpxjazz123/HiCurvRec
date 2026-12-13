## First stage complete - PASS (target-only)

`F_orth = F - E[F|(min d,max d)]`; residual is exactly `3*(T - E[T|stratum])`.

| gate | value |
|---|---:|
| `|rho(Fhat_orth, d_i+d_j)|` | **0.0512592** (<=0.3) |
| raw control `|rho|` | 0.966963 |
| moved fraction | **0.769981** |
| `t_C` variance | **0.00143219** |
| distinct `r_C` / `(t,beta)` | 13 / 14 |
| `orth_triangle_pearson` | 0.155759 |
| rank scope | `size>=8`, 4 components |
| excluded rank coverage | 0.257310 |
| rank-bad coverage | 0.0331384 (<=5%) |
| beta max | 0.625322 |
| target SHA | `e49da2f50b9d...` |

`quality_gate.status = PASS`; `t_constant=false`, `degree_equivalent=false`,
`rank_degenerate=false`, `beta_too_high=false`, `tl_too_large=false`,
`inert=false`.

Tests: target 12 passed; full tree 76 passed; `model/*.py` 4/4. No Stage2/SID/
Stage3/Stage4/R2/training. Independent whitebox audit is requested before
closing.
