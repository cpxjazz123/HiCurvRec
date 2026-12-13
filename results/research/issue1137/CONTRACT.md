# Issue #1137 contract - standard augmented Forman-Ricci

## Status

- `INFRA_MODE = FROZEN`.
- First stage only: curvature definition + target + unit tests + evidence.
- **No training**, no Stage2/SID/Stage3/Stage4/R2/replay.

## Curvature (authoritative)

For the fixed reciprocal graph `A`:

```text
F(e) = 4 - d_i - d_j + 3*T(e)
s    = mean_{e in E}|F(e)|
Fhat = F / s                         # signed dimensionless curvature
```

Truth table (all edge values): dyad `2`; triangle `3`; 4-cycle `0`; K4 `4`;
star K1,3 `0`; P4 `1/0/1`; K2,3 `-1`; K3,3 `-2`.

## Per-component target

```text
r_C    = clip(mean_{e in C} Fhat, -1, 1)
t_C    = exp(-1) * exp(-r_C)
beta_C = |mean_{e in C} Fhat| / (1 + |mean_{e in C} Fhat|)
L_C    = D_C - A_C
P0_C   = 11^T / n_C
Z'_C   = (1-beta_C) Z_C + beta_C exp(-t_C L_C) Z_C
```

`t_C` variance must be positive. Heat weights may underflow to `0`; only
`weights >= 0` and finite output are required. The zero mode weight is exactly
`1`; `P0 Z' = P0 Z` at `<1e-10`.

## Gates (any failure blocks Stage2)

1. `t_C * lambda_2(C) <= 20`, `beta_C <= 0.9`, and `rank(H_t Z_C) >= 8`
   for components with at least 8 nodes; violation coverage `>5%` of valid
   nodes is FAIL. The rank scope is explicit because a 2-node dyad cannot
   have rank 8.
2. Moved-item coverage: `||Z'-Z|| > 1e-8` must cover at least `5%` of valid
   items.
3. Edge-level `Spearman(Fhat, d_i+d_j)` must have `|rho| <= 0.9`; otherwise
   the mechanism is degree-weighting-equivalent and is not eligible for
   Stage2.

## Immutable boundaries

- Copy source: `stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
- Fixed graph/items/train; no `W⊙K`, no edge-weight update, no graph build.
- `model/*.py` 4/4 byte-identical; codebook `256/256/256`; rank 32.
