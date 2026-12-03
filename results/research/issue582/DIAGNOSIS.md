# Issue #582 diagnosis — bounded Cauchy positive-curvature kernel

## Prior evidence

- `#579` full-strength Gaussian positive kernel: graphwedge 2,610; graphm3 2,366.
- `#580` efficiency gate: graphwedge 2,568; graphm3 2,362.
- The positive kernel on graphm3 was `[1.000, 1.094]`; the issue proposes a
  bounded Cauchy kernel with `alpha_+=sqrt(sum_{c>0} c^2)`, giving
  `[1.062, 2.721]` on graphm3 and `[1.244, 3.029]` on graphwedge.

## Competing hypotheses

| id | statement | status | evidence |
|---|---|---|---|
| H1 | Cauchy positive kernel expands the m3 contrast while preserving zero-curvature degeneracy | `SUPPORTED` | target identity: `alpha_plus=1.0255`, `K_sph in [1.0621, 2.7211]`; diagonal 0 |
| H2 | Stronger positive contrast improves graphm3 Stage3 | `UNTESTED` | gate B not run because gate A failed |
| H3 | Cauchy positive kernel keeps graphwedge >=2,481 | `REFUTED` | 2,472 < 2,481 |

## Decision

Gate A failed, so per the issue's execution order gate B was not run.  No
reference retraining or seed retry.

## Six pre-training questions

1. **Problem.** Does a bounded heavy-tailed positive kernel improve the
   graphm3 positive-curvature contrast without breaking graphwedge?
2. **Evidence.** Cauchy target contrast is 2.7× on graphm3; wedge has a larger
   positive range as designed.
3. **Mechanism.** Replace the bounded spherical kernel with a two-scale Cauchy
   kernel driven by `alpha_+`.
4. **Difference.** Only the positive-kernel functional form changes; the
   zero-diagonal and full negative-curvature paths are inherited.
5. **Metrics.** Gate A/B hits; kernel range; diagonal max; top singular values.
6. **Knowledge if it fails.** Shows that larger positive contrast alone is not
   sufficient and can harm the wedge gate.
