# Issue #855 VERIFY — single shared K_geo v23 operator, five frozen targets

One reference implementation (`verify_reference.py`) of the v23 kernel formula — no motif branch, no lookup, no `K_- * K_+` — bound only through each motif's frozen calibration and motif adjacency. No training, no candidate-tree edits.

## 1. Reference formula vs the five frozen targets

| motif | edges | valid | kernel weights vs arm (max abs) | kernel distribution vs identity (max abs) | coords Procrustes | max |Δcoord| | effective rank | K≡1 at zero curvature | positive/finite | diag=0 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| wedge | 230728 | 9913 | **0.0e+00** | **0.0e+00** | 2.52e-08 | 8.04e-07 | 27.098 | True | True | True |
| m4 | 786506 | 9754 | **0.0e+00** | **0.0e+00** | 2.46e-08 | 3.30e-06 | 24.389 | True | True | True |
| m3 | 146894 | 7852 | **0.0e+00** | **0.0e+00** | 2.43e-08 | 1.91e-06 | 31.343 | True | True | True |
| recip | 7156 | 2052 | **0.0e+00** | **0.0e+00** | 2.50e-08 | 9.53e-07 | 31.953 | True | True | True |
| ffl | 71310 | 6883 | **0.0e+00** | **0.0e+00** | 2.42e-08 | 1.29e-06 | 4.240 | True | True | True |

The kernel weights are bit-identical to every arm's own implementation (`0.0`), the kernel distribution is bit-identical to every frozen identity (`0.0`), and the rebuilt coordinates match the frozen targets at the SVD/float32 tolerance (Procrustes ≤2.53e-8, max |Δcoord| ≤3.3e-6). The undirected arms are explicitly symmetric (`(A - A^T).nnz == 0`); ffl is the directed arm (`symmetric: null`, one-sided diffusion, stored CSR order).

## 2. Reproducibility ledger

| motif | model/*.py 4 files | SID sha | target sha | hits/R@10/NDCG@10 | checkpoint | Stage4 | R2 ledger | replay |
|---|---|---|---|---|---|---|---|---|
| wedge | 4/4 | True | True | True | True | True | True (52 files) | True |
| m4 | 4/4 | True | True | True | True | True | True (53 files) | True |
| m3 | 4/4 | True | True | True | True | True | True (52 files) | True |
| recip | 4/4 | True | True | True | True | True | True (51 files) | True |
| ffl | 4/4 | True | True | True | True | True | True (51 files) | True |

`model/*.py`: **20/20** byte-identical to the `graphcoord/TIGER_2018_<motif>_rq` source baselines; ledger cross-check overall **PASS**.

## 3. Verdict

**PASS.** One shared K_geo v23 formula, with zero motif branching, reproduces all five frozen arms' kernel weights exactly and their targets to SVD tolerance; the five Stage2/Stage3/Stage4/R2 chains are internally consistent and the 20 model files are untouched. The five-motif v23 series is closed with reviewer-grade reproducibility evidence.

