# Issue #834 DIAGNOSIS — why v21 is 103 hits below v11, and the v22 fix

## 1. The only formula difference at the wedge is the local block-weight sign

Both kernels use the same calibration (`issue572`), curvature gain, affine envelope
(`a=-0.27813`, `b=0.26995`, `[-4.51394, 0.50510]`), `s_abs`/`s_global`, weights
`2.0/0.5/0.2`, and `q25` scale. At the wedge `alpha = 1` and the score transition `w = 0`, so the
single difference is

```
v11:  w_k = |c_k| / Σ|c|        (unsigned)
v21:  w_k =  c_k  / Σ|c|        (signed)
```

The negative block (`c_0 = -0.31871453`) carries `+0.14184213` in v11 and `-0.14184213` in v21.

## 2. What that sign does

| quantity | v11 | v21 |
|---|---|---|
| local-score Spearman | — | **0.5783** (half the scores reorder) |
| Δ local score | — | mean `0.1715`, std `0.4097`, `corr(Δ, neg-term)=1.0` |
| kernel Spearman | — | **0.9999973** |
| top-2000 kernel overlap | — | 1988 / 2000 |
| kernel sign flip (crossing 1) | — | **0.636%** |
| kernel Δ | — | mean abs `0.00287`, max `0.00684` |
| diffusion top-16 singular cos | — | min **0.999743**, mean 0.999967 |
| target 10-NN Jaccard (3000 items) | — | mean **0.9175**, none < 0.5 |
| target Procrustes | — | **0.04347** |

So the spectral/low-frequency geometry is essentially preserved; the perturbation is a
near-tie re-ranking of the local score (Spearman 0.578) that flips only 0.64% of kernel edges.

## 3. Why 0.0435 Procrustes becomes −103 hits: the L1 hard cluster

| Stage2 / Stage3 | v11 | v21 |
|---|---|---|
| l1_hard_er | 18.7604 | **19.1359** |
| quant_error | 0.12758 | **0.13167** |
| effective_rank | 11.6456 | **11.5568** |
| L1 codebook occupancy | **245** | 243 |
| L1 / L2 / L3 collision | 0.975307 / 0.359303 / 0.038198 | 0.975509 / 0.349022 / 0.041322 |
| L1 first-loss | **12,191** | 12,434 |
| L2 first-loss | 7,742 | **7,654** |
| L3 first-loss | 1,488 | **1,371** |
| full-SID first-loss | 782 | 847 |
| L2\|L1 | **0.38463** | 0.37964 |
| L3\|L2 | 0.69250 | **0.70730** |
| hits@10 | **2,569** | 2,466 |

Two L1 codes are lost (245→243), quantisation error rises 4.1e-3, and **+243 rows fail at L1**;
the deep structure actually improves (L2 first-loss −88, L3 first-loss −117, L3|L2 +0.0148) but
cannot compensate because an L1 failure caps recall. The +243 L1 failures (offset by 41 fewer
L2/L3/full failures) produce the −103 hits. Row-level: 501 hits lost, 398 gained; 65 of the lost
hits fail exactly at v21's L1, 69 of the gained hits fail at v11's L1.

**Root cause: the signed local weight flips the negative block's contribution, and the resulting
near-tie re-ranking changes the RQ L1 cluster boundary. The diffusion spectrum and local
neighborhoods are nearly unchanged, so this is a quantisation-boundary effect, not a broken
geometry.**

## 4. v22: the manifold-gated blend

```
alpha = clip(rho * exp(-(rho-1)^2), 0, 1),  rho = negative_mass / 0.14184213
w     = (1 - alpha) * c/Σ|c| + alpha * |c|/Σ|c|
```

At the wedge `alpha = 1` → exactly v11's unsigned local score. At all-positive motifs `alpha = 0`
→ exactly the v20 signed score. The formula is continuous, parameter-free, uses only the
manifold curvature vector, has no motif branch / lookup / `K_- * K_+`, and keeps
`K ≡ 1` at zero curvature.

## 5. Offline evidence

| item | value |
|---|---|
| v22 target sha | `59a717cc079a6be114b3758f0f506205ef908216cecee82478c792e3491e38b7` |
| Procrustes v22 vs v11 | **2.24e-10** |
| max raw / coords difference | `2.33e-10` / `1.19e-7` |
| kernel min / max / mean | `0.1606435 / 1.16742346 / 0.67124171` (v11: `…/ 1.16742346 / 0.67124171`) |
| Procrustes v22 vs #579 | 0.50713 (unchanged; the forbidden double kernel is not reproduced) |
| m3 / m4 / ffl | `alpha = 0` exactly → v20 signed score bitwise |
| recip | `alpha = 7.65e-8`; kernel max abs Δ **2.04e-8** |

v22 restores the v11 mechanism at the wedge (the regression is removed by construction); the
Stage2/Stage3 outcome must be measured in the next authorized run. It does not approach #579:
that gap remains the forbidden `K_- * K_+` edge assignment (#830).
