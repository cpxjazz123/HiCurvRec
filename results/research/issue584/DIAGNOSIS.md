# Issue #584 diagnosis — Bonnet-Myers heat-kernel diffusion

## Prior evidence

- #579 full Ricci v3: wedge 2,610; graphm3 2,366.
- #580 efficiency gate: wedge 2,568; graphm3 zero-curvature 2,362.
- #582 Cauchy positive kernel: wedge 2,472 (gate A fail).
- The heat proposal adds `kappa * (0.5 S^3 + 0.25 S^4)` when
  `kappa=min(c*)>0`; wedge has negative curvature so kappa=0 and must reduce
  exactly to #579.

## Competing hypotheses

| id | statement | status | evidence |
|---|---|---|---|
| H1 | kappa=0 on wedge makes the heat target bit-identical to #579 | `SUPPORTED` | target sha `c41e1cd7…`, same as #579 |
| H2 | kappa=0.381 on graphm3 activates higher-order diffusion and changes the spectrum | `SUPPORTED` | target top `1.770883, 1.452636, 1.452583, …`; diagonal 0 |
| H3 | higher-order diffusion improves graphm3 Stage3 | `REFUTED` | 2,346 < 2,362 (#580 zero-curvature) |
| H4 | heat path keeps graphwedge >=2,481 | `SUPPORTED` | 2,599 |

## Six pre-training questions

1. **Problem.** Does higher-order heat diffusion escape the all-positive
   curvature graphm3 confinement without harming wedge?
2. **Evidence.** `kappa=0.3813` on m3; `kappa=0` on wedge; the operator matches
   the dense matrix to `<1e-12` and has zero diagonal.
3. **Mechanism.** Add `kappa(0.5 S^3+0.25 S^4)` to `S+0.5S^2`, remove the
   diagonal exactly, and SVD the matrix-free operator.
4. **Difference.** Changes only the diffusion polynomial after the same Ricci
   kernel; no new kernel weights.
5. **Metrics.** Stage3 hits, target top-10, kappa, diagonal max.
6. **Knowledge if it fails.** Determines whether the graphm3 gap is a
   slow-mixing problem or a target/geometry problem.

## Result

The heat operator is exact but **reduces** graphm3 to 2,346, 16 below the
zero-curvature branch.  Slow mixing is therefore not the missing factor.
