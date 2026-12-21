# Round 156 report: G8 item-shared global view attention

## Mechanism and target

- G8 keeps exact G_uniform replay initialization (`max_abs_diff=0.0`), frozen projections, and the identical G7 objective `L_global_pearson + L_local_contrastive / log(N-1)`, but replaces per-item attention scorer MLPs with one shared 3-view logit vector (`GlobalViewFusion`), initialized to zero (uniform 1/3 for fully available items), masked per item by view availability.
- Target: `rq2_G8_global_view_attention`; sha256 `c052168a905690d8e0b3042578e8197c75a6848fdc9c23802ec588bb4c83fa85`; content_digest `c5855e6cf62dca94fd46fa8b468c45d2d4b1cdfe827f3f6eab1b6b1486609884`.
- Two independent Stage2 MCP target runs bitwise identical (`arrays_equal=true`, `target_sha256_equal=true`, `content_digest_equal=true`).
- Uniform replay final loss `0.5582905`; G8 initial loss `1.2461216`; final loss `1.2461167`.
- Global logits after training: C4 `+0.004721`, K1,3 `-0.003625`, P4 `-0.001565`; effective attention means C4 `0.319069`, K1,3 `0.340014`, P4 `0.340917`; projection norms unchanged from G_uniform.

## Structure and SID diagnostics

| Metric | G_uniform | G3 | G4 | G5 | G6 | G7 | G8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target effective rank | 27.3148 | 27.4980 | 27.5084 | 27.8508 | 8.5281 | 27.2971 | 27.2515 |
| Valid JSD Pearson | 0.413085 | 0.415918 | 0.415872 | 0.444075 | 0.250466 | 0.416073 | 0.413105 |
| Valid JSD top-10 overlap | 0.056903 | 0.056387 | 0.056279 | 0.057364 | 0.040385 | 0.056333 | 0.056903 |
| Same-anchor valid hierarchy joint | 0.360547 | 0.364063 | 0.364063 | 0.369531 | 0.316016 | 0.363281 | 0.361328 |
| L1 distinct codes | 52 | 57 | 58 | 83 | 109 | 59 | 48 |
| L2 distinct prefixes | 4072 | 4314 | 4185 | 5525 | 6005 | 4290 | 3984 |
| L3 collision | 0.048176 | 0.047571 | 0.049889 | 0.032151 | 0.032151 | 0.051199 | 0.053114 |
| L1 hard ER | 0.796989 | 0.790287 | 0.805870 | 0.854594 | 0.875464 | 0.784071 | 0.784555 |
| Conditional G3 bits | 1.758423 | 1.664796 | 1.704174 | 1.179679 | 1.045084 | 1.697174 | 1.820786 |

- Stage5 validation paired target hits vs G_uniform: top-1 86 vs 77 (`+0.0364 pp`, p=`0.00391`), top-5 276 vs 272 (`+0.0162 pp`, p=`0.4807`), top-10 523 vs 529 (`-0.0243 pp`, p=`0.3915`).
- Target neighbor overlap at top-10 vs G_uniform: `0.992774`; target geometry is nearly identical to G_uniform, while SID L1 distinct dropped to `48` (below uniform `52`) and conditional G3 rose to `1.820786` (above uniform `1.758423`).

## Stage4 T5 result

| Mechanism | R@5 | R@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| G_uniform (native dynamic vocab) | 0.081463 | 0.101122 | 0.068170 | 0.074553 |
| G3 (uniform init, frozen projections, global JSD) | 0.079566 | 0.097974 | 0.066530 | 0.072432 |
| G4 (G3 + residual alpha=0.5) | 0.076377 | 0.095592 | 0.063894 | 0.070058 |
| G5 (uniform init, joint co-adaptation) | 0.073712 | 0.092645 | 0.061409 | 0.067480 |
| G6 (local top-10 contrastive only) | 0.078920 | 0.096964 | 0.066808 | 0.072604 |
| G7 (global + normalized local top-10) | 0.079889 | 0.100153 | 0.066840 | 0.073358 |
| **G8 (item-shared global view attention)** | **0.078112** | **0.096601** | **0.064922** | **0.070885** |

- Variant: `TIGER_2018_motifgraphsid_G8_global_view_attention_rq`; 4-card 150 epochs, count-only result per MCP policy; checkpoint sha256 `c6f2cdce4676304e8e3d06469efc37bb1b7b542dbeb2caa2703b16daf6d2731b`.
- G8 is below G7 by `0.3552 pp` R@10 and below G_uniform by `0.4521 pp` R@10 (`-0.3351/-0.3248/-0.3668 pp` R@5/NDCG@5/NDCG@10 vs uniform).
- G8 layer hits: L1 22097 (first loss 2675), L2 5418, L3 3066, full 2393; L2|L1 `0.2452`, L3|L2 `0.5659`.

## Verification

- Stage5 runtime suite: `36 passed` (`stage5_suite.log`).
- G8 tree tests: `18 passed` (`tree_tests.log`).
- Stage3 RQ-VAE via MCP: run `stage2_5dae0afb92e14ef6ab836d719cfb40f4`, 4-card 1000 epochs, SID sha256 `aa1b716a77d321c7a07674e724f69caab294337cdf18d0cfeb30bc9b52de3e03`.
- Stage5 collect bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G8_global_view_attention_rq/TIGER_2018_motifgraphsid_G_uniform_rq/c052168a9056_615be08d3c01/collect.json`.

## Interpretation

- H156-1 is refuted: replacing per-item scorers with item-shared global view logits did not reduce R@10 gap to uniform (`0.096601` vs G7 `0.100153`, G_uniform `0.101122`) despite SID improvements in L1 distinct (`48` vs uniform `52`) and conditional G3 (`1.8208` vs uniform `1.7584`).
- Target geometry was nearly identical to G_uniform (top-10 overlap `0.992774`, Pearson `0.413105` vs `0.413085`), yet downstream T5 dropped (`0.096601`), while L3 collision worsened (`0.053114` vs uniform `0.048176`) and L3|L2 prediction fell (`0.5659`). Small target changes produce large deterministic SID/T5 shifts; per-item attention was not the remaining bottleneck.
- H156-2 supported: global shared view weighting with the G7 objective is insufficient. G7 remains best adaptive variant; next hypothesis G9 should directly regularize per-item attention probabilities toward uniform (explicit KL/base anchor rather than G4's ineffective residual blend), keeping G7 objective and frozen projections, to control attention deviation without collapsing target geometry or fragmenting coarse SID.
