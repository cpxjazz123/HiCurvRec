# Issue #545 mutations

Each mutation is constructed inline in `tests/test_curvdiff_mutation.py` and compared with the
production function; the detector is the named assertion, not a crash.

| # | mutation | detector |
|---|---|---|
| A | Möbius cross term with the `x²`/`y²` coefficients swapped (the first-draft bug) | `test_mobius_cross_term_mutation` (production ≠ mutant > 1e-4 and production = law-of-cosines reference) |
| B | drop the per-block RMS division at `c = 0` | `test_block_scale_mutation` (production = scaled Euclidean; mutant differs) |
| C | flip the curvature sign (`c → -c`) | `test_curvature_sign_mutation` (positive vs negative distances differ; reference sign) |
| D | remove the `r_eff` anti-antipodal guard | `test_antipodal_guard_mutation` (production norm < `tan β/√c`; unguarded norm exceeds it) |
| E | replace `log(γD/d)` with a squared log without γ | `test_loss_scale_mutation` (production invariant; mutant changes under the scale shift) |
| F | standardize masked rows instead of zeroing them | `test_masked_row_mutation` (masked frame rows must be exactly zero) |
