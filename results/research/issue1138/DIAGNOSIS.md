# Issue #1138 diagnosis

## Inherited defect (#1137)

Standard augmented Forman `F=4-d_i-d_j+3T` was degree-dominated:
`|Spearman(Fhat, d_i+d_j)| = 0.966963`, degree-term variance 2000.85 vs
triangle-term variance 346.76. The v57 target was therefore not identifiable
from degree weighting and did not enter Stage2.

## v58 orthogonalization

`F_orth = F - E[F | (min(d_i,d_j), max(d_i,d_j))]`. Within a stratum the degree
term is constant, so the residual is exactly `3 (T - E[T|stratum])`.

| diagnostic | value | gate |
|---|---:|---|
| `|Spearman(Fhat_orth, d_i+d_j)|` | **0.0512592** | `<=0.3` PASS |
| raw control `|Spearman(Fhat, d_i+d_j)|` | 0.966963 | confirms the mutation |
| `moved_fraction` | **0.769981** (1,580 items) | `>=0.05` PASS |
| `t_C` variance | **0.00143219** | `>0` PASS |
| `distinct_r_values` | **13** | `>=3` PASS |
| `distinct (t,beta)` pairs | 14 | disclosure |
| `orth_triangle_pearson` | **0.155759** | nonzero |
| raw `triangle_pearson` | -0.420470 | reference |

## Rank / degeneracy

- `rank_scope = components with size >= 8` (explicit; 4 components).
- `excluded_rank_coverage = 0.257310` (items in size<8 components).
- `rank_scope_min = 2`; node-weighted `rank_bad_coverage = 0.0331384` (<=5%),
  so the gate passes. The two low-rank components are reported, not hidden.
- `max_t_lambda_2 = 0.735759`, `max_t_lambda_max = 46.8908`,
  `max beta = 0.625322`, all within the contract gates.

## Stratum resolution

- 1,063 strata; 53.53% of strata have at least two edges, covering 86.19% of
  edges. 179 items (8.72%) lie in single-edge strata where the residual is
  identically zero.
- 195 dyad components (390 items); `distinct_r_values = 13` and
  `distinct (t,beta) = 14`, so the representation is not near-constant.

## Decision

`quality_gate.status = PASS`; the v58 target is eligible for the separately
authorized pilot issue. This issue remains target-only and does not run Stage2,
SID, Stage3, Stage4, R2, replay or training.
