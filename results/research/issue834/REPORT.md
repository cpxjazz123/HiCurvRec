# Issue #834 REPORT — graphwedge K_geo v22

## 1. Root cause of the −103 hits (v11 2,569 vs v21 2,466)

The only wedge formula difference is the local block weight sign (v11 `|c_k|/Σ|c|`, v21
`c_k/Σ|c|`). The negative block `c_0=-0.31871453` flips `+0.14184213 → -0.14184213`.

| quantity | value |
|---|---|
| local-score Spearman | **0.5783** (half the scores reorder) |
| kernel Spearman / top-2000 overlap | 0.9999973 / 1988 |
| kernel sign flips (cross 1) | **0.636%**; mean abs Δ 0.00287, max 0.00684 |
| diffusion top-16 singular cos | min **0.999743** |
| target 10-NN Jaccard (3000 items) | **0.9175** |
| target Procrustes | 0.04347 |
| `l1_hard_er` v11→v21 | 18.7604 → **19.1359** |
| quant_error / effective_rank | 0.12758 → **0.13167** / 11.6456 → **11.5568** |
| L1 occupancy | **245 → 243** |
| L1 first-loss | **12,191 → 12,434 (+243)** |
| L2 / L3 first-loss | 7,742 → **7,654** / 1,488 → **1,371** |
| L2\|L1 / L3\|L2 | 0.38463 → 0.37964 / 0.69250 → **0.70730** |
| hits@10 | **2,569 → 2,466 (−103)** |

The diffusion spectrum and item neighborhoods barely move; the damage is the RQ **L1 cluster
boundary** absorbing the near-tie re-ranking: +243 L1 first-losses, partially offset by −88 L2
and −117 L3 first-losses. Row-level: 501 hits lost, 398 gained; 65 lost hits fail at v21's L1.

## 2. v22 formula

```
alpha = clip(rho * exp(-(rho-1)^2), 0, 1),  rho = negative_mass / 0.1418421284
w_k   = (1-alpha) c_k/Σ|c| + alpha |c_k|/Σ|c|
z     = 2(1-gate)(1-w_trans) s_abs + 0.5 s_global + [(1-w_trans)(0.2+0.8 gate)+w_trans] s_local
K     = exp(g_eff * amplitude(z))   (v20 shell; at wedge alpha=1, gate=0, w_trans=0)
```

Pure manifold `c` (frozen calibration), no motif branch, no lookup, no `K_- * K_+`; zero
curvature/gain returns exact ones; the weighted adjacency is explicitly zero-diagonal and
symmetric.

## 3. Offline validation

- v22 target sha `59a717cc079a6be114b3758f0f506205ef908216cecee82478c792e3491e38b7`;
  Procrustes vs v11 **2.24e-10**, max raw/coords difference `2.33e-10`/`1.19e-7`.
- vs #579 Procrustes **0.50713** (the forbidden gap remains).
- five motifs: m3/m4/ffl `alpha=0` exactly (v20 score bitwise); recip `alpha=7.649e-8`,
  kernel max abs delta **2.04e-8**.
- `56 passed`; 4-rank gloo DDP finite/nonzero; red mutation (forcing signed) captured.
- No Stage2/SID/Stage3/Stage4 was started (Part 1).

## 4. Expected next step

With the target numerically equal to v11, the next authorized Stage2/3 run should recover the
v11 mechanism (2,569 baseline); v22 does not approach #579, whose edge assignment is the
forbidden double kernel (#830).
