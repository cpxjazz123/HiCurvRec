# K_geo v23 — unified formula, per-motif calibration, refutation matrix

## 1. Shared operator (one implementation, no motif branch)

For motif adjacency `A` (stored CSR order), `D = diag(row-sum)` and:

```
S = D^-1/2 A D^-1/2          (undirected arms)
S = D^-1/2 A                 (directed ffl arm)
G = S + (1/2) S S            (zero diagonal, explicit subtraction)
```

Four block distances `b_k` come from the frozen calibration (`curvdiff` exp/mobius/log; one shared implementation across all five arms); `sigma_k` is the block-median distance. With `r = (b/sigma)^2`:

```
alpha = rho exp(-(rho-1)^2),  rho = sum(-c)_+ / sum|c|
gate  = 1 - exp(-max(rho-1,0)^2)
w     = clip((std|c|/mean|c| - 0.265)/0.02, 0, 1)
s_abs    = 1 - (||b||/scale)^2,  scale = (1-alpha) q50 + alpha q25
s_global = 1 - mean(r)
w_local  = (1-alpha) c/sum|c| + alpha |c|/sum|c|
s_local  = sum_k w_local,k (1 - r_k)
score    = 2(1-gate)(1-w) s_abs + 0.5 s_global + [(1-w)(0.2+0.8 gate)+w] s_local
```

Amplitude (v23 canonical, alpha-weighted centring):

```
z_bal = z - alpha q50(z);  u = z_bal / scale(z_bal)
f_bal = cap u/(cap+|u|),  cap = 0.40509366/gain
f_blend = (1-w) f_bal + w tanh(z);  amp_bal = (1-gate) f_blend + gate tanh(z)
m_asym = clip(-0.27813 + 0.26995 z, -4.51394, 0.50510)
amp = (1-alpha) amp_bal + alpha m_asym
K = exp(gain * clip(||c||/||c_ref||,0,1) * amp)
```

Zero curvature (`c = 0`) returns `K ≡ 1` exactly (verified); `K` is positive, finite, and the undirected weighted adjacency is explicitly zero-diagonal and symmetric.

## 2. Per-motif calibration

| motif | norm | curvatures | gain | alpha | gate | w | abs/norm/local weight |
|---|---|---|---:|---:|---:|---:|---|
| graphwedge | sym | [-0.3187, 0.6222, 0.6609, 0.6451] | 0.405094 | 1.0000 | 0.0000 | 0.0000 | 2.0000 / 0.5 / 0.2000 |
| graphm4 | sym | [0.0604, 0.3088, 0.0694, 0.5151] | 0.116375 | 0.0000 | 0.0000 | 1.0000 | 0.0000 / 0.5 / 1.0000 |
| graphm3 | sym | [0.5917, 0.5433, 0.5109, 0.3813] | 0.160922 | 0.0000 | 0.0000 | 0.0000 | 2.0000 / 0.5 / 0.2000 |
| graphrecip | sym | [-0.9943, -0.9941, 0.4974, 0.1855] | 0.468278 | 0.0000 | 1.0000 | 1.0000 | 0.0000 / 0.5 / 1.0000 |
| graphffl | left | [0.6000, 0.3752, 0.6018, 0.2942] | 0.198030 | 0.0000 | 0.0000 | 1.0000 | 0.0000 / 0.5 / 1.0000 |

## 3. Refutation matrix

| issue | hypothesis | result | evidence |
|---|---|---|---|
| #830 | H1 | **REFUTED** | 0.50695 vs 0.50713; the signed change moves only 0.0435 |
| #830 | H2 | **REFUTED** | 0.9527/0.5782/0.6065/0.7925, all above 0.5069 |
| #830 | H3 | **REFUTED** | 0.5941/0.6769/0.7909/0.8525, all above 0.5069 |
| #830 | H4 | **SUPPORTED** | marginal/spectrum deltas <=0.066/0.008; Procrustes 0.507; L3|L2 0.7057 vs 0.6925 |
| #834 | H1_signed_local_weight | **SUPPORTED** | local weight flips the negative block +0.14184 -> -0.14184; v22 target Procrustes vs v11 2.24e-10 |
| #834 | H2_amplitude_or_score_transition | **REFUTED** | wedge alpha=1, w=0 in both; the affine envelope and q25 scale are identical |
| #834 | H3_spectral_breakage | **REFUTED** | diffusion top-16 cos min 0.999743; target 10-NN Jaccard 0.9175 |
| #834 | H4_quantisation_boundary | **SUPPORTED** | L1 occupancy 245->243, quant_error 0.1276->0.1317, L1 first-loss 12191->12434 (+243); L2/L3 first-loss improve |
| #839 | H1_L2_is_the_regression | **REFUTED** | v13 L2 collision 0.437714 vs v22 0.438218 (+0.0005); L2 first-loss 8279 vs 8270 (-9) |
| #839 | H2_L3_full_is_the_regression | **SUPPORTED** | L3 first-loss 979->1177 (+198); full 865->979 (+114); L1/L2 improve by 222 |
| #839 | H3_centering_is_the_only_difference | **SUPPORTED** | same gain/cap/f_bal/score; u=z/scale vs u=(z-q50)/scale |
| #839 | H4_v23_recovers_v13 | **SUPPORTED** | target sha d9ae3212..., raw/coords/mu/sd/valid/item_ids bitwise equal; Procrustes 2.2e-15 |
| #849 | H0_prior | **REFUTED_PRIOR** | issue830 H1-H3; issue834 H2/H3 |
| #849 | H1_second_order_beta | **REFUTED** | no beta improves eta2 on all five; per-motif optima conflict; m3/recip displacement 0.245/0.862 at beta=0.75 |
| #849 | H2_normalization | **REFUTED** | row/one-sided normalization drops eta2 30-83% on four motifs; ffl's one-sided base is best |
| #849 | H3_whitening | **REFUTED_IDENTITY** | per-column singular-value scaling cancels in standardize; Procrustes <= 2.7e-14 |
| #849 | H4_proxy_predicts_L1 | **REFUTED** | pearson(eta2,L1first)=-0.42; pearson(margin,L1first)=+0.50; recip highest eta2, 2nd-worst L1 first-loss |
| #849 | H5_operator_space_holds_L1_fix | **REFUTED** | L1 first-loss 12,292-13,600 (10.6%) invariant; no legal uniform variant dominates v23 |
| #853 | H1_graph_underweighted | **REFUTED** | raw 12.7-69.7x recon; effective 0.25-1.39x at frozen weight |
| #853 | H2_codebooks_learn_target | **REFUTED** | 0.0 gradient to all five codebooks (STE detaches) |
| #853 | H3_L1_lacks_target_info | **REFUTED** | L1 prefix = 76-93% of cumulative target R2 |
| #853 | H4_objectives_compatible | **REFUTED** | encoder cosine -0.36..-0.96 |
| #853 | H5_model_free_prefix_alignment | **REFUTED** | post-hoc prefix loss has zero encoder gradient; per-level STE needs model changes |
| #853 | H6_L1_is_alignment_imbalance | **REFUTED** | magnitude ample, codebooks unreachable, L1 carries most target variance |

The operator space (#849 H1–H5) and the alignment space (#853 H1–H6) are both exhausted under the three hard constraints; v23 is the legal Pareto frontier.

