# Issue #507 diagnosis

## Observation

#505 (`graphm3_curv`, R2 212) produced R@10 `0.090304` (2,237 hits) with all
three quantization curvatures pinned to the positive bound
`[0.2343, 0.2105, 0.1713]`, `l1_hard_er` collapsing from ~20 to `12.101` and L1
occupancy at `222/256`. The implementation audit found four defects that can
produce exactly that signature:

1. `CurvRQLayer.init_codebook` subtracted the code twice (parent already returns
   `x - e`), corrupting L2/L3 initialization.
2. The VQ loss detached `exp0(..., c)` on one side of each distance, cutting the
   `∂/∂c` path and breaking the numerator/denominator cancellation.
3. The global random-pair scale ratio contracts by `1 − ⅓cR²`, while the local
   VQ term contracts by `1 − (d−1)/d·⅔cR²`; on isotropic Gaussian data that is
   a 2× mismatch, which drives `c` to `+c_max` without any real geometry.
4. `.norm()` on coincident points yields `0/0` gradients.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H45 | Correcting the calibration removes the artificial positive drift; score recovers to ~Euclidean. | audit defect 3 | UNTESTED |
| H46 | The repaired mechanism beats Euclidean `graphm3`. | mechanism intent | UNTESTED |
| H47 | Even correctly implemented, curvature is net-negative. | #505 degraded layout | UNTESTED |

## Six pre-training answers

1. **Specific problem**: is the #505 failure real or implementation-induced?
2. **Evidence**: four line-level defects, each matching an observed symptom
   (double subtraction → L2/L3 corruption; truncated ∂/∂c + 2× scale mismatch →
   `+c_max` drift; unsafe norm → potential NaN).
3. **Mechanism action**: fix the four defects only; keep the same target,
   readout, schedule and budget.
4. **Substantive difference**: same tree family and hyper-parameters; only the
   audited code paths change.
5. **Falsifiable prediction**: curvature no longer pinned to `+c_max`; score
   either recovers (H45) or beats Euclidean (H46); remaining degradation ⇒ H47.
6. **What would refute the fix**: if the repaired run again drives all levels to
   `+c_max` with isotropic-like data, the audit's defect analysis is wrong.
