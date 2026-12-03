# Issue #580 diagnosis — efficiency-gated zero-diagonal Ricci

## Prior evidence

- `#579` confirmed the SciPy 1.13.1 defect: real graphm3 has 7,841 non-zero
  diffusion-diagonal entries (max `0.25`); explicit subtraction gives diagonal
  `0.0`.
- `#579` graphwedge reached 2,610 hits with the full-strength kernel; graphm3
  reached 2,366 with the full positive kernel.
- Calibration audit: graphwedge `g_rank=0.454021`, `g_dist=0.405094`; graphm3
  `g_rank=0`, `g_dist=0.160922`.

## Competing hypotheses

| id | statement | status | evidence |
|---|---|---|---|
| H1 | graphwedge should keep full curvature because its rank gain exceeds its distortion gain | `SUPPORTED` | `eta=0.454021/0.405094 -> 1.0` |
| H2 | graphm3 should collapse to zero curvature because `g_rank=0` | `SUPPORTED` | `eta=0`; target top `1.482250` |
| H3 | zero-curvature graphm3 recovers gate B (>=2,468) | `UNTESTED` | requires the frozen chain |
| H4 | efficiency gating keeps graphwedge >=2,481 | `UNTESTED` | requires the frozen chain |

## Six pre-training questions

1. **Problem.** Does a rank/distortion efficiency gate keep the wedge gain while
   removing the graphm3 positive-curvature perturbation?
2. **Evidence.** The two calibrated gains differ exactly as the issue describes;
   the zero-curvature target is the explicit-zero #488-like spectrum.
3. **Mechanism.** `eta = min(1, g_rank/(g_dist+1e-12))`; `c_eff=eta*c*`;
   the rest of the signed Ricci kernel and explicit zeroing are unchanged.
4. **Difference.** It changes only the curvature activation law, not the graph
   target construction or the full-strength kernel.
5. **Metrics.** Stage3 hits vs 2,481/2,468; `eta_rank`, `c_eff`, diagonal max,
   top-10 singular values, collision, quant_error, effective_rank.
6. **Knowledge if it fails.** Separates the benefit of zero-diagonal repair from
   the harm of positive curvature on graphm3.

## Note

The graphm3 `eta=0` target is the explicit-zero Euclidean spectrum
(`1.482250, 1.256015, ...`), which is close to but not identical to the archived
#488 target (`1.486512, 1.256488, ...`).
