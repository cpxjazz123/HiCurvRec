# Issue #855 REPORT — single-operator consistency and reproducibility ledger

## 1. Reference verification

`verify_reference.py` implements the v23 kernel once and binds it per motif only through the frozen
calibration (curvatures, gain, block scales) and the motif adjacency. The shared curvdiff block
distance is imported once (its function body is byte-identical across all four frozen curvdiff
modules). Per motif it recomputes weights, the weighted adjacency, diffusion coordinates (S+0.5 S²,
explicit zero diagonal, rank-32 SVD, standardisation) and compares with the frozen arm.

| motif | edges | kernel vs arm | distribution vs identity | Procrustes | maxΔ | K≡1 | pos/finite/diag0 |
|---|---:|---:|---:|---:|---:|---|---|
| wedge | 230,728 | 0.0 | 0.0 | 2.52e-8 | 8.0e-7 | True | True |
| m4 | 786,506 | 0.0 | 0.0 | 2.46e-8 | 3.3e-6 | True | True |
| m3 | 146,894 | 0.0 | 0.0 | 2.43e-8 | 1.9e-6 | True | True |
| recip | 7,156 | 0.0 | 0.0 | 2.50e-8 | 9.5e-7 | True | True |
| ffl | 71,310 | 0.0 | 0.0 | 2.42e-8 | 1.3e-6 | True | True |

## 2. Reproducibility ledger

`crosscheck.py` verifies each SUMMARY_V23 row against the Stage2 metrics (SID sha), the frozen
target identity, `test_final.json` (hits, R@10, NDCG@10, checkpoint sha), the Stage4 audit
(`verdict=PASS`, `archive_ready=true`), the R2 ledger entry (arm + SID sha12, 51–53 files) and the
per-issue replay log (`reduction_match=true`, `sid_chain=PASS`). `model/*.py` is 20/20
byte-identical to the graphcoord source baselines. Overall: **PASS**.

## 3. Verdict

PASS — the five-motif K_geo v23 series closes with reviewer-grade, machine-checkable evidence.
