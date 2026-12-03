# Issue #586 diagnosis — isotropic spectrum-preserving standardization

## Prior evidence

- `GC.standardize(raw, valid)` divides each column by its own standard
  deviation, cancelling the singular-value scale.  That is algebraically exact.
- #579/#580/#584 all used this column z-score; graphm3 stayed at 2,346–2,366.
- The proposed fix keeps a single global RMS scale `s_iso` and sets
  `sd = (s_iso, ..., s_iso)`, preserving the relative singular-value
  magnitudes in the Euclidean readout.

## Competing hypotheses

| id | statement | status | evidence |
|---|---|---|---|
| H1 | Isotropic standardization preserves the spectrum and unit global RMS | `SUPPORTED` | target identity `sd_min=sd_max=s_iso`; tests |
| H2 | The isotropic target changes Stage2 geometry vs column z-score | `SUPPORTED` | wedge collision 0.08547 vs #579 0.03659; SID sha differs |
| H3 | Isotropic standardization keeps graphwedge >=2,481 | `REFUTED` | 2,340 < 2,481 |
| H4 | Isotropic standardization improves graphm3 | `UNTESTED` | gate B not run because A failed |

## Six questions

1. **Problem.** Does preserving singular-value weights in the readout restore
   the L1/L2/L3 spectral hierarchy?
2. **Evidence.** The algebra is exact; the wedge target keeps raw top-10
   unchanged but changes `sd` from column-wise to one scalar.
3. **Mechanism.** `coords=(raw-mu)/s_iso`, `sd=s_iso`; all other kernel and
   zero-diagonal steps unchanged.
4. **Difference.** Only the normalization geometry changes.
5. **Metrics.** Gate A/B hits, target sd, column variance range, collision.
6. **Knowledge if it fails.** Shows that the column z-score is not a free
   algebraic loss in this pipeline; preserving spectrum can damage the
   quantization/recall tradeoff.

## Result

Gate A falls to 2,340; no gate-B run.  The spectral-preservation hypothesis is
refuted for this pipeline.
