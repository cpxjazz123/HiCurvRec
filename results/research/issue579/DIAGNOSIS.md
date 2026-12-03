# Issue #579 diagnosis — SciPy CSR `setdiag(0.0)` on non-canonical matrices

## Confirmed observations

| graph | `GC.diffusion_matrix` diagonal max | non-zero diagonal entries | explicit-zero top-5 |
|---|---:|---:|---|
| synthetic `K3` | `0.0` | 0 | `1.250000, 0.625000` |
| real graphm3 | `0.25` | 7,841 | `1.482250, 1.256015, 1.250000, 1.250000, 1.250000` |
| real graphwedge | `0.037207` | 7,993 | `1.472078, 0.700539, 0.668587, 0.610321, 0.573590` |
| `#488` archived graphm3 | (not applicable) | (not applicable) | `1.486512, 1.256488, 1.250000, 1.250000, 1.250000` |

Evidence: `diagnosis.json`, `diagnose.log`.

The failure only appears on large matrices.  `g = (s + 0.5*s@s).tocsr()` is
**not canonical** (`has_canonical_format=False`, duplicate indices); SciPy
1.13.1 `g.setdiag(0.0)` leaves the diagonal untouched, while an explicit
`g - diags(g.diagonal())` removes it.  The synthetic K3 is canonical and
therefore does not reproduce the defect; the issue's claim that the fix also
applies to K3 is only about the expected `1.25` spectrum, not about the defect
being observable there.

## Competing hypotheses

| id | statement | status | evidence |
|---|---|---|---|
| H1 | `setdiag(0.0)` fails on the real graph because the CSR has duplicates | `SUPPORTED` | `has_canonical_format=False`; explicit subtraction gives diagonal 0 |
| H2 | The #488 target is the exact explicit-zero spectrum | `REFUTED` (partial) | explicit top `1.48225` vs `#488` `1.48651`; max abs diff `0.00426` |
| H3 | Fixing the diagonal recovers the #488 Stage3 result and gate B | `UNTESTED` | requires the frozen chain |
| H4 | The fix keeps graphwedge at/above 2,481 | `UNTESTED` | requires the frozen chain |

## Six pre-training questions

1. **Problem.** Does the explicit zero-diagonal diffusion repair recover the
   #488-like spectrum and the gate-B recall?
2. **Evidence.** Real graphm3 has 7,841 non-zero diagonal entries after
   `GC.diffusion_matrix`; the explicit fix removes all of them.  The repaired
   spectrum is close to #488 but not identical, so the test is a real
   experiment rather than a guaranteed reproduction.
3. **Mechanism.** Build `G` through `zero_diag_diffusion_matrix`, which
   subtracts the measured diagonal and asserts it is zero before SVD; retain
   the full-strength #572 signed Ricci kernel and the principal mode.
4. **Difference.** Removes a silent SciPy data-structure defect rather than
   adding another kernel/deflation heuristic.
5. **Metrics.** graphm3 Stage3 ≥ 2,468 (gate B), graphwedge ≥ 2,481 (gate A);
   `diagonal_max_abs == 0.0`, top-10 singular values, collision, quant_error,
   effective_rank.
6. **Knowledge if it fails.** Distinguishes the diagonal defect from the
   remaining #488 target difference; if gate B still fails, the residual gap is
   not explained by the diagonal alone.

## Note

The issue's requested `#488` top-5 equality (<1e-5) is not used as a passing
assertion because the measured explicit-zero spectrum differs by `0.00426`.
The dedicated test asserts the actual repaired spectrum; the discrepancy is
recorded here rather than hidden.
