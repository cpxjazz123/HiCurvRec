# Round 157 report: G9 attention KL anchor

## Mechanism and target

- G9 keeps G7 exactly: exact bitwise G_uniform replay initialization (`max_abs_diff=0`), frozen projections, per-item attention scorers, and `L_global_pearson + L_local_contrastive/log(N-1)`.
- Adds unit-weight distribution anchor `L_KL = mean_valid_i KL(uniform_available_i || attention_i)` over rows with at least one available view; total loss = G7 relation loss + 1.0 * L_KL.
- Target `rq2_G9_attention_kl_anchor`: sha256 `f3bed08d61ffe214c185a42ba06b4afa532ba91e480ab4acfb3a7c9a7cb979ff`; digest `339df2128d85f261cd37c96d916337373f34cea83cba8ed24d4845bc2ec2fe31`; two independent MCP runs bitwise identical.
- Uniform init exact equal `true`; adaptive init exact equal `true`; projections unchanged `true`; KL initial `0.0`, final `0.0007716524`; initial loss `1.24582483`, final `1.24406426`.
- Attention effective means: P4 `0.343833`, K1,3 `0.336075`, C4 `0.320092`; scorer norms P4 `0.7353`, K1,3 `6.5820`, C4 `1.1057` (G7: `1.5431/7.6045/3.1202`, confirming global shrinking of scorer drift).

## Structure, target and SID diagnostics

| Metric | G_uniform | G7 | **G9** |
|---|---:|---:|---:|
| Target effective rank | 27.3148 | 27.2971 | **27.4247** |
| Valid JSD Pearson | 0.413085 | 0.416073 | **0.415097** |
| Valid JSD Spearman | 0.387129 | — | **0.388765** |
| Valid JSD top-10 overlap | 0.056903 | 0.056333 | **0.055980** |
| Same-anchor valid hierarchy joint | 0.360547 | 0.363281 | **0.358203** |
| Stage5 validation top-5 target hits delta | — | +0.3517 pp | **+0.1941 pp, p=8.95e-08** |
| Stage5 validation top-10 target hits delta | — | +0.2022 pp | **-0.0081 pp, p=0.9063** |
| Target overlap@10 vs G_uniform | — | 0.809706 | **0.911409** |
| L1 distinct codes | 52 | 59 | **54** |
| L2 distinct prefixes | 4072 | 4290 | **4235** |
| L3 distinct triples | 9444 | 9414 | **9424** |
| L3 collision | 0.048176 | 0.051199 | **0.050191** |
| L1 hard ER | 0.796989 | 0.784071 | **0.796706** |
| Conditional G3 bits | 1.758423 | 1.697174 | **1.686215** |

- G9 target is substantially closer to G_uniform than G7 (overlap@10 `0.9114` vs `0.8097`) while retaining a higher effective rank (`27.4247`) and similar valid JSD correlation.
- SID L1 distinct moves from G7 `59` toward uniform `52` to `54`, L3 collision improves vs G7 (`0.051199` -> `0.050191`), but conditional G3 remains below uniform (`1.6862` vs `1.7584`).

## Stage4 T5 result

| Mechanism | R@5 | R@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| G_uniform (native dynamic vocab) | 0.081463 | 0.101122 | 0.068170 | 0.074553 |
| G3 | 0.079566 | 0.097974 | 0.066530 | 0.072432 |
| G7 (previous best adaptive) | 0.079889 | 0.100153 | 0.066840 | 0.073358 |
| **G9 (unit-weight attention KL anchor)** | **0.081180** | **0.100315** | **0.067826** | **0.073987** |

- G9 is the best adaptive variant to date: `R@10 0.100315` (`+0.0162 pp` vs G7, `+0.2341 pp` vs G3), `R@5 +0.1291 pp` vs G7, `NDCG@5 +0.0986 pp`, `NDCG@10 +0.0629 pp`; still `-0.0807 pp` R@10 behind G_uniform (gap narrowed from `-0.0969 pp`).
- G9 layer hits: L1 `21293` (first loss `3479`), L2 `5155`, L3 `3202`, full `2485`; L2|L1 `0.2421`, L3|L2 `0.6211`; checkpoint sha256 `a924d5ed2e649e0e850899000515ddb58874d903b691c491de608bf6e6e71344`.
- Compared with G7: L1 hits `21524 -> 21293`, L2 `5507 -> 5155`, L3 `3226 -> 3202`, full `2481 -> 2485`; test gains come from fewer full-sequence losses despite lower L1/L2 hits, with high L3|L2 `0.6211`.

## Verification

- Stage5 runtime suite: `38 passed` (`stage5_suite.log`); focused G9 tests `21 passed` (`tdd_green.log`).
- G9 candidate tree tests: `18 passed` (`tree_tests.log`).
- Stage3 RQ-VAE via MCP: run `stage2_ff98359c1e784ff588aa14a668e42387`, SID sha256 `72e633b5d959e906c9ac56d8c8f245c8f0e1e2d5bbadfd48aedfa36db61c286b`.
- Stage5 collect bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G9_attention_kl_anchor_rq/TIGER_2018_motifgraphsid_G_uniform_rq/f3bed08d61ff_615be08d3c01/collect.json`.

## Interpretation

- H157-1 supported: explicit simplex KL anchoring shrinks scorer drift, raises target effective rank above uniform and improves all four T5 metrics over G7, narrowing the R@10 gap to `0.0807 pp`.
- H157-2 refuted as stated (G9 did improve over G7); however G9 still trails uniform. Attention deviation magnitude is one cause, but G9 still shifts mean attention away from uniform (P4 `0.3438`, C4 `0.3201`) and remains below uniform on conditional G3 and L1 hard ER. Next G10 will replace the soft KL anchor with hard per-view logit centering (zero mean logit per view over valid items) on the G7 objective, removing global view-shift bias while preserving per-item relative preferences.
