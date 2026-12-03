# Issue #576 diagnosis — the graphm3 "1.5000 collapse" is mostly a target artifact

## Observed phenomenon

`#574` found that the current Stage2 target for graphm3 has leading singular
values `1.5000, 1.5000, 1.5000, 1.4955, 1.3447, ...`, while the archived
`#488` target has `1.4865, 1.2565, 1.2500, ...`.  The issue reads this as 32
trivial `1.5` stationary modes of isolated small components.

## Measurements

| graph | nodes | components | sizes | plain top-4 | deflated top-4 |
|---|---:|---:|---|---|---|
| graphm3 | 9,922 | 2,074 | 1×7,843, 3×3, 2,070×1 | `1.5000, 1.5000, 1.5000, 1.4975` | `1.3514, 1.3331, 1.2980, 1.2749` |
| graphwedge | 9,922 | 10 | 1×9,913, 9×1 | `1.4774, 0.7975, 0.7675, 0.7207` | `0.7965, 0.7663, 0.7196, 0.6407` |

Evidence: `diagnosis_spectrum.json`, `diagnosis_spectrum_wedge.json`.

- There are **three** exact `1.5` modes and one near-`1.5` mode on graphm3, not
  32.  The exact `1.5` values come from three isolated 3-node components; the
  giant 7,843-node component contributes the `1.4975` principal mode.
- Deflation removes four dimensions on graphm3 and one on graphwedge.
  `orthogonality_max` is `6.2e-17` (graphm3) / `2.1e-16` (wedge), so the
  projector implementation is numerically exact.
- The `#488` target is not the true spectrum and is not reproducible under the
  Stage2 interpreter.  Rebuilding `graphm3.build_arrays` under
  `genrec_env_v2` (SciPy 1.13.1) gives a target byte-identical to the #574
  rebuild; the `#488` file was built under Python 3.10 / SciPy 1.15.3.
  `eigsh` on the current diffusion operator gives
  `1.500012, 1.500002, 1.499964, 1.495451, ...`, not the `#488` values.
- Deflation therefore **does not** recover `#488`'s spectrum; max
  `|deflated_top - ref_488_top| = 0.1418` on the raw triangle/kernel-free
  diagnostic.

## Competing hypotheses

| id | statement | status | evidence |
|---|---|---|---|
| H1 | 32 trivial `1.5` modes occupy top-32 and deflation recovers semantics | `REFUTED` | only 4 leading stationary/near-stationary modes; 2,070 components are isolated zero-degree rows |
| H2 | `#488` target is a SciPy/interpreter artifact, not the true spectrum | `SUPPORTED` | `#488` hash `25cc820c...`; Stage2 rebuild digest `ce4fd4fe...`; `eigsh` true top values |
| H3 | deflation reproduces the `#488` spectrum / 2,468 baseline | `REFUTED` | deflated top starts at `1.3514`; max difference `0.1418` |
| H4 | removing the stationary subspace still improves graphm3 Stage3 | `UNTESTED` | requires the frozen Stage2→Stage3 chain |
| H5 | full-strength Ricci + one-mode deflation keeps graphwedge ≥ 2,481 | `UNTESTED` | requires the frozen Stage2→Stage3 chain |

## Six pre-training questions

1. **Problem.** Does removing the stationary/near-stationary leading modes free
   semantic spectral dimensions and improve graphm3 Stage3?
2. **Evidence.** The four leading graphm3 modes are stationary/near-stationary;
   three are exact `1.5` and one is `1.4975`; the remaining spectrum starts at
   `1.3514` after projection.  The issue's "32 modes" count is wrong, so the
   experiment tests the actual four-mode removal, not the stated 32.
3. **Mechanism.** Project out the stationary subspace of the diffusion operator
   for every component; the leading semantic SVD is computed on
   `(I-P0) G (I-P0)`.  This directly targets the measured leading modes.
4. **Difference from prior work.** `#574` only scaled curvature; it did not
   change the spectral readout.  `#576` changes the SVD readout by an explicit
   orthogonal projection, while keeping the full-strength `#572` kernel.
5. **Metrics.** graphm3 Stage3 hits ≥ 2,468 (gate B); graphwedge ≥ 2,481
   (gate A); deflated top-10 and orthogonality are recorded as mechanism
   diagnostics.  A pass requires both gates.
6. **Knowledge if it fails.** We learn whether the leading stationary/principal
   modes carry useful recommendation signal, and whether the gate-B gap is
   target drift rather than kernel geometry.  This narrows the next round to
   target reconstruction rather than more curvature tuning.

## Important deviation from the issue text

The issue's synthetic test expects 40 isolated triangles to produce `1.5`
modes.  With the baseline `setdiag(0)` convention they produce `1.25`; the
deflection tests assert the true `1.25` and the projector nullspace instead of
the impossible `1.5`.  This is recorded rather than silently encoded as a
passing assertion.
