# Issue #780 diagnosis — v9 (2,415) vs v5 (2,541) root cause

## Phenomenon

Same graph, same frozen #572 calibration, same stable SVD, same Stage3 protocol; only the
kernel differs. v5 reaches 2,541 hits, v9 reaches 2,415 (−126). Layer evidence: v9 has a worse
`L2|L1` (0.3493 vs 0.3728) despite a better `L3|L2` (0.7563 vs 0.7187).

## Competing hypotheses

- **H-A (supported): the kernel field is the cause — v9 dropped the joint absolute scale and
  its `tanh` amplitude is symmetric.**
- H-B (refuted): the SVD/target construction differs. Both trees use the same stable
  `zero_diag` SVD, same calibration and same motif adjacency; `model/*.py` identical.
- H-C (inconclusive but bounded): run-to-run noise. No second seed is allowed (§19g), so this
  is not testable here; the mechanism divergence measured below is far larger than training
  variation observed elsewhere (~118 hits on ffl) and is targeted directly.

## Measurements (`DIAGNOSIS_V9_VS_V5.json`, 230,728 wedge edges)

| item | v5 | v9 |
|---|---:|---:|
| kernel min / mean / max | 0.1606 / 0.6719 / 1.2270 | 0.6674 / 0.9838 / 1.4159 |
| enhanced / damped share | 7.29% / 92.71% | 42.60% / 57.40% |
| Block-0 far edges (`d0 ≥ 8`, 51,840) mean K | **0.2522** | **1.0077** |

- Kernel-field correlation: Pearson **0.0016**, Spearman **0.0488** (log-space Pearson 0.0070).
- Divergence: 79.52% of edges differ by >10%, 40.95% by >50%, 27.58% by >100%; 40.84% of edges
  disagree on the enhance/damp side of one.
- Joint scale: `q25(D_full) = 3.917`; the far Block-0 mean `s_abs = −5.741`. v9 has no joint
  term, so those edges keep K≈1.01 (mean), while v5 damps them to 0.25. v9's symmetric floor
  `exp(−g) = 0.6669` is never reached exactly (share 0), i.e. it cannot damp far edges at all.
- Target coordinates: Procrustes of v9 onto v5 (9,913 valid rows) gives scale 0.495 and
  residual **0.869** (86.9% of Frobenius norm left), so the two kernels produce materially
  different coordinate targets, not a small perturbation.

## Conclusion

The v9 regression is explained by (a) removal of the joint `D_full` term that suppressed
51,840 far Block-0 edges (v5 0.25 vs v9 1.01) and (b) the symmetric `exp(g·tanh z)` range that
cannot go below `exp(−g)=0.667`. The v10 design therefore restores the v5 joint term and
replaces the lookup map with a bounded asymmetric analytic logistic.

## Six pre-design questions

1. **Problem**: v9's kernel does not suppress far joint-geodesic edges and cannot damp below
   0.667.
2. **Evidence**: the measurements above; kernel correlation ≈ 0 and 40.8% sign disagreement.
3. **Why v10 acts on it**: v10 reintroduces `2.0·s_abs` and a bounded asymmetric map with floor
   `exp(−g·Q)=0.198`, ceiling `exp(g·P)=1.225`, transition centre `τ·ln(P/Q)`.
4. **Difference from v9**: joint scale restored; amplitude asymmetric and bounded; no lookup
   table, no motif branch, no binary switch.
5. **Judgement**: unit invariants here; the Stage3 recall gate belongs to the second-segment
   run issue.
6. **Knowledge if the second segment fails**: the v5 advantage would not come from the
   measured far-edge suppression alone, and the next mechanism must change the target
   construction rather than re-weighting the same edge field.
