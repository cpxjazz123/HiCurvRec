# Issue #1138 report - degree-orthogonalized Forman target

## Result

**PASS (first stage, target-only).** The degree-orthogonalized residual removes
the #1137 degree-equivalence failure and preserves the heat/zero-mode
identities.

| metric | v58 |
|---|---:|
| `F_orth` scale | 1.4043180089 |
| `F` signed min/max/mean | -139 / 3 / -35.18809391 |
| `|rho(Fhat_orth, d_i+d_j)|` | 0.0512592 |
| raw `|rho|` control | 0.966963 |
| moved fraction | 0.769981 |
| `t_C` variance | 0.00143219 |
| distinct `r_C` | 13 |
| distinct `(t,beta)` | 14 |
| `orth_triangle_pearson` | 0.155759 |
| rank scope | `size>=8`; 4 components |
| excluded rank coverage | 0.257310 |
| rank-bad coverage | 0.0331384 |
| beta max | 0.625322 |
| target SHA | `e49da2f50b9d...` |

## Gate

`quality_gate.status = PASS`; `t_constant=false`, `degree_equivalent=false`,
`rank_degenerate=false`, `beta_too_high=false`, `tl_too_large=false`,
`inert=false`, `r_near_constant=false`.

## Tests

- target tests: **12 passed**
- full tree: **76 passed**
- `model/*.py`: 4/4 byte-identical to base
- codebook: `(256,256,256)`

## Boundary

No Stage2, SID, Stage3, Stage4, R2, replay, training or tuning. Target NPZ and
its two base inputs are host-local/untracked; a clean checkout skips the target
tests with the missing filenames. `moved` uses threshold `1e-8` with mean
displacement `0.0229434`; `218/235` components have `beta=0`, and
`rho(beta_C, mean degree_C)=0.681123` is disclosed.
