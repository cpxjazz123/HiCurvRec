# OVERHEAD_TABLE — K_geo v23 construction cost and inference overhead

## 1. Offline construction cost (single CPU run, wall clock)

| motif | edges | valid | kernel (s) | target SVD (s) | total (s) | zero-curvature (s) | relative increment | peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wedge | 230728 | 9913 | 6.278 | 13.352 | 19.630 | 12.015 | +0.634 | 5315.7 |
| m4 | 786506 | 9754 | 1.043 | 60.408 | 61.451 | 52.481 | +0.171 | 5315.7 |
| m3 | 146894 | 7852 | 4.012 | 12.236 | 16.248 | 16.682 | -0.026 | 6958.2 |
| recip | 7156 | 2052 | 1.310 | 6.728 | 8.039 | 2.636 | +2.049 | 6958.2 |
| ffl | 71310 | 6883 | 3.998 | 12.436 | 16.433 | 9.943 | +0.653 | 6958.2 |

## 2. Model parameters (CPU instantiation, no training)

- RQ-VAE parameter total: **1149472** on every arm and on the `graphcoord` source baseline (identical `model/*.py`, identical parameter inventory).
- Auxiliary graph readout (`Linear(32->32)`): **1056** parameters, used only during Stage2 training and discarded for Stage3 inference.
- Stage3 T5: non-embedding parameters **5377664** on all five arms; the vocabulary is 778--807 (total 5477248--5480960), a data-determined SID token range (the embedding table scales with it; the kernel itself adds **0** parameters).
- The curvature kernel runs only in the offline target construction; the Stage3 architecture and SID namespace are unchanged, so the kernel adds zero inference parameters or FLOPs.
