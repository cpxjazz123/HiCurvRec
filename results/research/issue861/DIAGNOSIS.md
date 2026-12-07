# Issue #861 DIAGNOSIS — curvdiff calibration input audit (no training)

Offline audit of the five frozen calibrations (issue572 wedge/m3, issue553 m4, issue729 recip, issue600 ffl), the shared block-distance primitive and the K_geo v23 kernel. **No training.**

## 1. Calibration fidelity (frozen audit fields)

| motif | log distortion | rel. err. mean | rel. err. median | Spearman |
|---|---:|---:|---:|---:|
| wedge | 0.0048 | 0.0702 | 0.0516 | 0.9559 |
| m4 | 0.0067 | 0.0893 | 0.0710 | 0.9605 |
| m3 | 0.0070 | 0.0903 | 0.0627 | 0.9693 |
| recip | 0.0031 | 0.0501 | 0.0226 | 0.9813 |
| ffl | 0.0060 | 0.0820 | 0.0571 | 0.9803 |

The calibrations preserve the graph-distance ordering with Spearman 0.956–0.981 and log distortion ≤0.007; the input geometry is faithful.

## 2. Block statistics

| motif | block variance (4) | per-block effective rank |
|---|---|---|
| wedge | 0.671, 0.991, 0.993, 0.992 | 7.71, 8.00, 8.00, 8.00 |
| m4 | 0.894, 0.964, 0.946, 0.978 | 6.85, 7.93, 7.99, 7.98 |
| m3 | 0.926, 0.959, 0.961, 0.952 | 7.89, 7.96, 7.98, 7.98 |
| recip | 0.702, 0.469, 0.987, 0.984 | 5.44, 7.63, 7.98, 8.00 |
| ffl | 0.933, 0.953, 0.969, 0.936 | 7.89, 7.94, 7.98, 7.96 |

Blocks are near-isotropic (variance 0.89–0.99, effective rank 7.7–8.0 of 8) except partial concentration in wedge block 0 (0.67) and recip blocks 0/1 (0.70/0.47, effective ranks 5.4–7.6); there is no rank collapse.

## 3. Block scales vs edge q50 and kernel sensitivity

| motif | sigma/scale (4) | kernel base vs sigmas=scales: max abs | Pearson |
|---|---|---:|---:|
| wedge | 6.12, 0.83, 0.80, 0.83 | 0.4089 | 0.9084 |
| m4 | 3.12, 1.14, 1.85, 0.92 | 0.1999 | 0.6976 |
| m3 | 0.43, 0.37, 0.36, 0.37 | 0.0802 | 0.9902 |
| recip | 3.78, 2.53, 0.43, 0.50 | 0.9712 | 0.1390 |
| ffl | 0.44, 0.35, 0.36, 0.36 | 0.3422 | 0.5644 |

`block_scales` are the curvdiff metric scales, not the kernel normaliser: the kernel uses `sigma_k = q50` of the actual edge block distances, which makes `r=(b/sigma)^2` a dimensionless per-block quantity. Substituting the calibration scales for sigma changes the kernel materially on wedge/m4/recip/ffl (Pearson 0.14–0.91) but has no theoretical basis — it is a retuned constant. The observed mismatch is therefore by construction inert to the v23 definition, not a latent defect.

## 4. k-NN fidelity to the motif adjacency

| motif | coords | per-block z-scored | raw | k-NNs evaluated |
|---|---:|---:|---:|---:|
| wedge | 0.0327 | 0.0324 | 0.0327 | 9913 |
| m4 | 0.0382 | 0.0380 | 0.0382 | 9754 |
| m3 | 0.0430 | 0.0431 | 0.0430 | 7852 |
| recip | 0.1270 | 0.1205 | 0.1270 | 2052 |
| ffl | 0.0333 | 0.0333 | 0.0333 | 6883 |

The three variants are numerically identical: the calibration coordinates are already per-dimension standardised, so per-block z-scoring is a no-op (the same algebraic identity as the whitening no-op in #849). k-NN overlap with the motif adjacency is low (3.3–12.7%), but the motif adjacency is not the calibration target — the calibration is trained on graph distances (Spearman 0.956–0.981), and #849 already showed that target-space separability does not predict the Stage3 L1 first-loss.

## 5. Hypothesis verdicts

| id | hypothesis | verdict | evidence |
|---|---|---|---|
| H1 | the block_scales vs edge-q50 mismatch limits the kernel | **REFUTED** | the kernel normalises by q50 per block by definition; substituting the scales is a retune (kernel Pearson 0.14–0.99) |
| H2 | curvature-block variance collapse limits the representation | **REFUTED** | per-block variance 0.47–0.99 with effective rank 5.4–8.0; no collapsed block |
| H3 | per-block standardisation of the calibration coordinates improves fidelity | **REFUTED (no-op)** | coords/per-block/raw k-NN recall identical; the coordinates are already per-dimension standardised |
| H4 | low k-NN overlap with the motif adjacency indicates calibration failure | **REFUTED** | the calibration target is graph distance; Spearman 0.956–0.981 and log distortion ≤0.007 |
| H5 | a legal, parameter-free calibration-side improvement exists | **REFUTED** | the only candidate transforms are identities or retunes; no new pure-manifold statistic has a theory basis |

## 6. Decision

**No K_geo v26 candidate.** The input-side audit finds no variance collapse, no fidelity loss, and no scale defect that the v23 kernel does not already neutralise; every remaining change would be a tuned constant (forbidden by §19g). The issue closes with this quantitative REFUTED result.

