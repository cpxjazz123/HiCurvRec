# Issue #865 VERDICT — measured construction cost, zero kernel parameters at inference

**C1–C3 satisfied. No training; no candidate/model/tools/Stage3/assets edits.**

| motif | edges | kernel (s) | SVD (s) | total (s) | zero-curv. (s) | rel. incr. | peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| wedge | 230,728 | 6.278 | 13.352 | 19.630 | 12.015 | +0.634 | 5,315.7 |
| m4 | 786,506 | 1.043 | 60.408 | 61.451 | 52.481 | +0.171 | 5,315.7 |
| m3 | 146,894 | 4.012 | 12.236 | 16.248 | 16.682 | −0.026 | 6,958.2 |
| recip | 7,156 | 1.310 | 6.728 | 8.039 | 2.636 | +2.049 | 6,958.2 |
| ffl | 71,310 | 3.998 | 12.436 | 16.433 | 9.943 | +0.653 | 6,958.2 |

(The m3 negative increment is ARPACK run-to-run variance on equal operations; recip's large relative
increment is +5.4 s absolute on a 2.6 s base. Peak RSS is the process high-water mark, cumulative
across motifs.)

- RQ-VAE: **1,149,472 parameters / 19 named groups, identical on the five arms and the graphcoord
  source baseline** (CPU forward shapes identical).
- Auxiliary graph readout `Linear(32→32)`: **1,056** parameters, Stage2 training only, discarded at
  inference.
- Stage3 T5: non-embedding **5,377,664** identical on all five arms; vocabulary 778–807 (the
  data-determined SID token range; totals 5,477,248–5,480,960). **The curvature kernel adds 0
  parameters and 0 inference FLOPs.**
- pytest parses the tex and matches the JSONs: **3 passed**.
