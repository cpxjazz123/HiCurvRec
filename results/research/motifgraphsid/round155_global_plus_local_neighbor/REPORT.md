# Round 155 report: G7 global correlation plus normalized local neighbor supervision

## Mechanism and target

- G7 keeps exact G_uniform replay initialization (`max_abs_diff=0.0`), frozen projections, attention-only training; phase 2 minimizes `L_G7 = L_global_pearson + L_local_contrastive / log(N-1)` over the 3087 train-support items (fixed equal weight, `k=10`, temperature 1.0, deterministic row top-10 positives, self excluded).
- Target: `rq2_G7_global_plus_local_neighbor`; sha256 `9982a29ce528f99f44d618b6337c949fb2b24438076d3f7a265c68347bbd748d`; content_digest `c01585637bdfacee291b979bc7b3b6e932ee93a7312053cdbd2433fecf6614ec`.
- Two independent Stage2 MCP target runs bitwise identical (`arrays_equal=true`, `target_sha256_equal=true`, `content_digest_equal=true`).
- Uniform replay final loss `0.5582905`; G7 initial loss `1.2457882`; final loss `1.2422111`.
- Effective attention means: `C4 0.327151`, `K1,3 0.320884`, `P4 0.351965`; projection norms unchanged from G_uniform.

## Structure and SID diagnostics

| Metric | G_uniform | G3 | G4 | G5 | G6 | G7 |
|---|---:|---:|---:|---:|---:|---:|
| Target effective rank | 27.3148 | 27.4980 | 27.5084 | 27.8508 | 8.5281 | 27.2971 |
| Valid JSD Pearson | 0.413085 | 0.415918 | 0.415872 | 0.444075 | 0.250466 | 0.416073 |
| Valid JSD top-10 overlap | 0.056903 | 0.056387 | 0.056279 | 0.057364 | 0.040385 | 0.056333 |
| Same-anchor valid hierarchy joint | 0.360547 | 0.364063 | 0.364063 | 0.369531 | 0.316016 | 0.363281 |
| L1 distinct codes | 52 | 57 | 58 | 83 | 109 | 59 |
| L2 distinct prefixes | 4072 | 4314 | 4185 | 5525 | 6005 | 4290 |
| L3 collision | 0.048176 | 0.047571 | 0.049889 | 0.032151 | 0.032151 | 0.051199 |
| L1 hard ER | 0.796989 | 0.790287 | 0.805870 | 0.854594 | 0.875464 | 0.784071 |
| Conditional G3 bits | 1.758423 | 1.664796 | 1.704174 | 1.179679 | 1.045084 | 1.697174 |

- Stage5 validation paired target top-10 hits vs G_uniform: candidate 579 vs 529, delta `+0.2022 pp`, McNemar p=`9.50e-5`; top-5 `+0.3517 pp`, p=`2.45e-13`; top-1 `+0.2102 pp`, p=`1.81e-9`.
- Target neighbor overlap at top-10 vs G_uniform: `0.809706`, restoring local geometry (vs G6 `0.137311`, G5 `0.326164`).

## Stage4 T5 result

| Mechanism | R@5 | R@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| G_uniform (native dynamic vocab) | 0.081463 | 0.101122 | 0.068170 | 0.074553 |
| G3 (uniform init, frozen projections, global JSD) | 0.079566 | 0.097974 | 0.066530 | 0.072432 |
| G4 (G3 + residual alpha=0.5) | 0.076377 | 0.095592 | 0.063894 | 0.070058 |
| G5 (uniform init, joint co-adaptation) | 0.073712 | 0.092645 | 0.061409 | 0.067480 |
| G6 (local top-10 contrastive only) | 0.078920 | 0.096964 | 0.066808 | 0.072604 |
| **G7 (global + normalized local top-10)** | **0.079889** | **0.100153** | **0.066840** | **0.073358** |

- Variant: `TIGER_2018_motifgraphsid_G7_global_plus_local_neighbor_rq`; 4-card 150 epochs, count-only result per MCP policy; checkpoint sha256 `4aecea6c8951d46e35a10b2ec8d9297cdf5bfc0b1db05120121bc6f303901b27`.
- G7 is the best adaptive variant in Rounds 151-155: `+0.2180 pp` R@10 vs G3, `+0.0456 pp` vs G6, still `-0.0969 pp` R@10 vs G_uniform (`-0.1574/-0.1330/-0.1195 pp` R@5/NDCG@5/NDCG@10 vs G_uniform).
- G7 layer hits: L1 21524 (first loss 3248), L2 5507, L3 3226, full 2481; L2|L1 `0.2559`, L3|L2 `0.5858`.

## Verification

- Stage5 runtime suite: `34 passed` (`stage5_suite.log`).
- G7 tree tests: `18 passed` (`tree_tests.log`).
- Stage3 RQ-VAE via MCP: run `stage2_33d42d010dbc4e71b2c2b05be3775008`, 4-card 1000 epochs, SID sha256 `4b9b07c4d111c037099ffe6b4a89bef51d65463b3239f3b3e318796c1812c918`.
- Stage5 collect bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G7_global_plus_local_neighbor_rq/TIGER_2018_motifgraphsid_G_uniform_rq/9982a29ce528_615be08d3c01/collect.json`.

## Interpretation

- H155-1 is supported: adding normalized local top-10 neighbor contrastive loss to global Pearson correlation recovers target geometry (effrank `27.297`, valid Pearson `0.4161 > G3 0.4159 > uniform 0.4131`), improves SID L1 Hard ER to `0.784071` (best across all arms, vs G3 `0.790287`, uniform `0.796989`), and raises test R@10 to `0.100153` (`+0.2180 pp` vs G3, `+0.0456 pp` vs G6).
- H155-2 is supported: G7 still trails G_uniform by `0.0969 pp` R@10 (`-0.1574 pp` R@5, `-0.1330 pp` NDCG@5, `-0.1195 pp` NDCG@10). G7 increases L1 distinct codes (`52 -> 59`) and lowers conditional G3 (`1.7584 -> 1.6972`) while improving L1 ER; per-item attention still fragments coarse SID prefix structure slightly.
- Decision: retain G7 as best adaptive fusion variant; do not reject the direction. Next hypothesis G8: replace per-item attention scorers with item-shared global view weights (3 logits initialized uniform, frozen projections) trained with the same G7 global+normalized-local objective, testing whether removing per-item fragmentation preserves coarse SID sharing and closes the remaining `-0.0969 pp` gap to G_uniform.
