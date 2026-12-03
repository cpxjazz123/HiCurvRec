# Issue #589 diagnosis — dual geometry heads

## Prior evidence

- #579: graphwedge 2,610 (L1/L2 gains, L3 loss); graphm3 2,366.
- #584: heat kernel graphm3 2,346 (worse).
- #587: isotropic v2 graphwedge 2,411 (spectrum preserved but collision 0.0442).
- The issue proposes a second `head_local` on `sg[s2]+q3` with a manifold target.

## Competing hypotheses

| id | statement | status | evidence |
|---|---|---|---|
| H1 | The dual head preserves the #579 spectral target and adds a local target | `SUPPORTED` | dual targets: spec top matches #579; local isotropic RMS 1 |
| H2 | The local loss backpropagates to L3 codebook/encoder | `REFUTED` | residual STE cancels the encoder path and detaches codebooks; test shows only `head_local` receives gradient |
| H3 | The dual head improves graphm3 Stage3 | `SUPPORTED` (partial) | 2,396 vs #579 2,366 (+30), still below 2,468 |
| H4 | The dual head keeps graphwedge | `SUPPORTED` | 2,512 ≥ 2,481 |

## Six questions

1. **Problem.** Does a second local-geometry head repair the L3/4th-code loss
   without disturbing L1/L2?
2. **Evidence.** The local target is available from the same calibration; the
   dual target contains both coordinate sets.
3. **Mechanism.** `head_local` sees `sg[s2]+q3` and a manifold target; the graph
   loss is weighted by curvature.
4. **Difference.** Adds a second readout and target, not a new kernel.
5. **Metrics.** Gate A/B hits, L1/L2/L3 first failures, target identity.
6. **Knowledge.** The frozen residual STE means the local branch cannot reach
   the L3 codebook/encoder; only the readout is trained. This limits the
   mechanism.

## Important implementation limit

The issue requires a non-zero L3 codebook gradient from `L_local`.  With the
frozen `x_q = x + (x_q-x).detach()` VQ STE, the local loss has **zero** gradient
to every codebook and to the encoder; it trains `head_local` only.  The
dedicated test records this actual behaviour.  Changing the quantizer would
violate the frozen baseline, so this is reported as a mechanism limitation, not
silently patched.
