# Issue #849 DIAGNOSIS — five-motif K_geo v23 close-out and the L1 bottleneck

All numbers are offline recomputations from the frozen v23 weighted adjacencies and the
frozen Stage2 SIDs; **no Stage2/Stage3/Stage4 run happened in this issue**.

## 1. Frozen five-motif v23 chain

| motif | issue | SID sha12 | l1_hard_er | P / N | C (bits) | L3 col | hits | L1 first | L2 first | L3 first | full SID | L2\|L1 | L3\|L2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wedge | #836 | f7d1faf4dc33 | 15.392 | 0.09200 / 0.00598 | 2.1679 | 0.0419 | 2497 | 12474 | 7727 | 1268 | 806 | 0.3717 | 0.7226 |
| m4 | #828 | 4982fe4a2dea | 13.052 | 0.07593 / 0.00582 | 2.9605 | 0.0364 | 2372 | 12419 | 7964 | 1308 | 709 | 0.3553 | 0.7020 |
| m3 | #840 | 2dde0aa605a1 | 13.255 | 0.09131 / 0.00689 | 2.2483 | 0.0790 | 2414 | 12292 | 8174 | 1047 | 845 | 0.3450 | 0.7569 |
| recip | #844 | c321a59e24e4 | 18.952 | 0.11105 / 0.00586 | 1.7949 | 0.0519 | 2289 | 12681 | 7343 | 1674 | 785 | 0.3927 | 0.6474 |
| ffl | #848 | 0679167b04ac | 11.237 | 0.05898 / 0.00525 | 2.8696 | 0.0250 | 2292 | 13600 | 7493 | 691 | 696 | 0.3293 | 0.8122 |

Deep structure is strong everywhere (L3|L2 0.647–0.812); L1 first-loss spans only 12,292–13,600 (spread 1,308 rows, 10.6%) while hits span 2,289–2,497.

## 2. Baseline target diagnostics (frozen v23 coordinates)

| motif | valid | nnz | η²(L1) frozen | η²(L1) rebuild | acc frozen | acc rebuild | mean margin | eff. rank32 | top-1 share | rebuild-vs-frozen Procrustes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wedge | 9913 | 230728 | 0.2931 | 0.2931 | 0.2340 | 0.2340 | -0.0508 | 27.10 | 0.093 | 2.524e-08 |
| m4 | 9754 | 786506 | 0.2195 | 0.2195 | 0.1760 | 0.1760 | -0.1989 | 24.39 | 0.109 | 2.459e-08 |
| m3 | 7852 | 146894 | 0.1862 | 0.1857 | 0.0842 | 0.0788 | -0.5615 | 31.34 | 0.045 | 2.469e-01 |
| recip | 2052 | 7156 | 0.3793 | 0.3793 | 0.2856 | 0.2802 | -0.3012 | 31.95 | 0.036 | 2.501e-08 |
| ffl | 6883 | 71310 | 0.1294 | 0.1294 | 0.1642 | 0.1642 | -0.0845 | 4.24 | 0.475 | 2.422e-08 |

The rebuild reproduces the frozen targets to 2.5e-8 on wedge/m4/recip/ffl. m3 is the exception: the tree builder reproduces its frozen target exactly (1.9e-15, `M3_RECON.log`), but a CSR round-trip re-orders storage and SciPy's `setdiag(0.0)` quirk on a non-canonical `s@s` is order-sensitive (7,832 entries, max 0.392, `M3_G.log`), so m3's variant deltas are measured against the rebuild base (frozen base η² 0.1862 / acc 0.0842 vs rebuild 0.1857 / 0.0788).

**Metric stability**: recip's rebuild differs from the frozen target by Procrustes 2.5e-8, yet its nearest-centroid accuracy moves 0.2856→0.2802 and its margin 0.283→0.293 — ties flip. Accuracy has a ≈0.005 noise floor and the margin a ≈0.01 floor; **only η² is stable at these perturbation scales**, so the variant decision uses η² and Procrustes.

## 3. Operator variants (Δ vs the rebuild base)

| motif | variant | Procrustes | η²(L1) | Δη² | acc(L1) |
|---|---|---:|---:|---:|---:|
| wedge | beta0.0 | 0.6699 | 0.2736 | -0.0195 | 0.2227 |
| wedge | beta0.25 | 0.1278 | 0.2914 | -0.0017 | 0.2309 |
| wedge | beta0.75 | 0.0326 | 0.2945 | +0.0014 | 0.2361 |
| wedge | beta1.0 | 0.0618 | 0.2956 | +0.0025 | 0.2373 |
| wedge | norm_sym | 0.0000 | 0.2931 | +0.0000 | 0.2340 |
| wedge | norm_left | 1.0958 | 0.1548 | -0.1383 | 0.1407 |
| wedge | norm_row | 1.2995 | 0.0516 | -0.2415 | 0.0401 |
| wedge | whiten | 0.0000 | 0.2931 | -0.0000 | 0.2340 |
| m4 | beta0.0 | 0.3470 | 0.2230 | +0.0035 | 0.1669 |
| m4 | beta0.25 | 0.2345 | 0.2249 | +0.0054 | 0.1691 |
| m4 | beta0.75 | 0.0191 | 0.2203 | +0.0008 | 0.1769 |
| m4 | beta1.0 | 0.2920 | 0.2383 | +0.0188 | 0.1828 |
| m4 | norm_sym | 0.0000 | 0.2195 | +0.0000 | 0.1760 |
| m4 | norm_left | 1.2082 | 0.1684 | -0.0511 | 0.1543 |
| m4 | norm_row | 1.3068 | 0.1120 | -0.1075 | 0.1096 |
| m4 | whiten | 0.0000 | 0.2195 | -0.0000 | 0.1760 |
| m3 | beta0.0 | 0.4601 | 0.1709 | -0.0149 | 0.0674 |
| m3 | beta0.25 | 0.2713 | 0.1874 | +0.0016 | 0.0781 |
| m3 | beta0.75 | 0.2454 | 0.1866 | +0.0009 | 0.0795 |
| m3 | beta1.0 | 0.2476 | 0.1872 | +0.0015 | 0.0801 |
| m3 | norm_sym | 0.0000 | 0.1857 | +0.0000 | 0.0788 |
| m3 | norm_left | 1.3258 | 0.1220 | -0.0638 | 0.1061 |
| m3 | norm_row | 1.3564 | 0.1092 | -0.0765 | 0.0439 |
| m3 | whiten | 0.0000 | 0.1857 | +0.0000 | 0.0788 |
| recip | beta0.0 | 1.1686 | 0.2178 | -0.1615 | 0.1706 |
| recip | beta0.25 | 0.8706 | 0.3325 | -0.0468 | 0.1983 |
| recip | beta0.75 | 0.8623 | 0.3864 | +0.0071 | 0.2690 |
| recip | beta1.0 | 0.8927 | 0.3980 | +0.0187 | 0.2602 |
| recip | norm_sym | 0.0000 | 0.3793 | +0.0000 | 0.2802 |
| recip | norm_left | 1.1712 | 0.3460 | -0.0333 | 0.1740 |
| recip | norm_row | 1.3167 | 0.2226 | -0.1567 | 0.1106 |
| recip | whiten | 0.0000 | 0.3793 | +0.0000 | 0.2802 |
| ffl | beta0.0 | 0.8832 | 0.1140 | -0.0154 | 0.0753 |
| ffl | beta0.25 | 0.3503 | 0.1451 | +0.0157 | 0.1611 |
| ffl | beta0.75 | 0.1452 | 0.1251 | -0.0043 | 0.1565 |
| ffl | beta1.0 | 0.2000 | 0.1234 | -0.0060 | 0.1527 |
| ffl | norm_sym | 1.3711 | 0.1163 | -0.0131 | 0.0471 |
| ffl | norm_left | 0.0000 | 0.1294 | +0.0000 | 0.1642 |
| ffl | norm_row | 1.1169 | 0.1192 | -0.0102 | 0.0694 |
| ffl | whiten | 0.0000 | 0.1294 | -0.0000 | 0.1642 |

## 4. Hypothesis verdicts

| id | hypothesis | verdict | evidence |
|---|---|---|---|
| H0 | marginal kernel signs / amplitude maps / score transitions can move the L1 geometry | **REFUTED (prior, #830/#834)** | Procrustes moves ≤0.066, spectral deltas ≤0.008 (#830); amplitude/transition identical at wedge alpha=1 (#834 H2) |
| H1 | a single SECOND_ORDER β improves L1 separation on all five motifs | **REFUTED** | β=0.75/1.0 raise η² on 4/5 but degrade ffl (0.1294→0.1251/0.1234); ffl prefers β=0.25 (0.1451), recip/wedge prefer β=1.0, and the per-motif optima conflict; β=0.75/1.0 displace m3 by 0.245/0.248 and recip by 0.862/0.893 |
| H2 | row or one-sided normalization can replace the symmetric operator | **REFUTED** | row/left normalization drop η² by 30–83% on wedge/m4/m3/recip at Procrustes 1.10–1.36; for ffl the one-sided base is already best (the symmetric variant drops η² 0.1294→0.1163 and accuracy 0.164→0.047) |
| H3 | spectral whitening improves the target | **REFUTED (identity)** | dividing by singular values cancels exactly in `standardize` (per-column affine); Procrustes ≤2.7e-14, η² equal to 1e-15 |
| H4 | target-space L1 separability predicts the Stage3 L1 first-loss | **REFUTED** | pearson(η², L1 first-loss) = −0.42, pearson(margin, L1 first-loss) = +0.50 (wrong sign), pearson(l1_hard_er, L1 first-loss) = −0.37; recip has the highest η² (0.379) yet the 2nd-worst L1 first-loss (12,681); ffl has the lowest η² (0.129) and the worst L1 first-loss (13,600) |
| H5 | the L1 bottleneck can be addressed inside the legal diffusion-operator space | **REFUTED** | every legal variant either degrades some motif's η², moves coordinates far beyond the rebuild floor, or requires a motif-specific constant (= motif branching, forbidden); the L1 first-loss is motif-invariant (12,292–13,600) and does not follow the target geometry |

## 5. Decision

**No K_geo v24 candidate is created.** No single legal operator choice dominates v23 across the five motifs: the preferred β differs per motif (ffl 0.25, m3 0.75, wedge/recip 1.0, m4 1.0 in η² but 0.75 in displacement), the preferred normalization differs (symmetric for four, one-sided for ffl), whitening is an exact identity, and the L1-separability proxy does not predict the Stage3 L1 first-loss. Per §19g no tuned constant may be selected from this grid and no training is allowed here, so v23 remains the Pareto frontier of the legal mechanism space and the issue closes with this negative, fully quantified result.

The residual L1 bottleneck lies outside the frozen mechanism surface (model/*.py zero-diff, Stage3 untouched): it is motif-invariant and uncorrelated with the codebook error and the target geometry, pointing at the encoder/candidate structure rather than the diffusion kernel.

