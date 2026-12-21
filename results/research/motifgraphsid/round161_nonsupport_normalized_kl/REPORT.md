# Round 161 report: G13 non-support-normalized KL anchor

## Mechanism and target

- G13 keeps G9 per-item adaptive attention on all items, uniform-init frozen projections, G7 objective, and unit KL weight.
- Normalizes the KL anchor mean over relation non-support valid rows only; support rows are unanchored, and non-support rows are not gated (soft KL only).
- Target `rq2_G13_nonsupport_normalized_kl`: sha256 `f117b12d9897fb86e51d0296c37fff9c24ecce8c1aebeb31590a0baa9d7ea9c4`; digest `d3fa32bc22cbc4bc4d84f9a47dbbbf46e66f772ad148c64ab2b11ae4d83863da`; two independent MCP runs bitwise identical.
- Uniform init exact equal `true`; adaptive init exact equal `true`; projections unchanged `true`; kl_anchor_non_support_only `true`; KL initial `0.0`, final `0.00074854`; initial loss `1.24582349`, final `1.24414548`.
- Attention means: valid P4 `0.342839`, K1,3 `0.337345`, C4 `0.319816`; support means P4 `0.328283`, K1,3 `0.336156`, C4 `0.335562`; support std P4 `0.008798`, K1,3 `0.013812`, C4 `0.008388`; non-support std P4 `0.046719`, K1,3 `0.043909`, C4 `0.085653`; scorer norms P4 `0.6893`, K1,3 `6.3287`, C4 `1.0954`.

## Structure, target and SID diagnostics

| Metric | G_uniform | G7 | G9 | G13 |
|---|---:|---:|---:|---:|
| Target effective rank | 27.3148 | 27.2971 | 27.4247 | **27.4404** |
| Valid JSD Pearson | 0.413085 | 0.416073 | 0.415097 | **0.414950** |
| Valid JSD Spearman | 0.387129 | — | 0.388765 | **0.388703** |
| Valid JSD top-10 overlap | 0.056903 | 0.056333 | 0.055980 | **0.055736** |
| Same-anchor valid hierarchy joint | 0.360547 | 0.363281 | 0.358203 | **0.357031** |
| Stage5 validation top-1 target hits delta | — | +0.2102 pp | +0.0323 pp | **+0.0243 pp, p=0.4966** |
| Stage5 validation top-5 target hits delta | — | +0.3517 pp | +0.1941 pp | **+0.2062 pp, p=8.63e-09** |
| Stage5 validation top-10 target hits delta | — | +0.2022 pp | -0.0081 pp | **-0.0081 pp, p=0.9036** |
| Target overlap@10 vs G_uniform | — | 0.809706 | 0.911409 | **0.915168** |
| L1 distinct codes | 52 | 59 | 54 | **49** |
| L2 distinct prefixes | 4072 | 4290 | 4235 | **3971** |
| L3 distinct triples | 9444 | 9414 | 9424 | **9370** |
| L3 collision | 0.048176 | 0.051199 | 0.050191 | **0.055634** |
| L1 hard ER | 0.796989 | 0.784071 | 0.796706 | **0.789399** |
| Conditional G3 bits | 1.758423 | 1.697174 | 1.686215 | **1.801228** |

- G13 improves L1 coarse consolidation (`49` distinct), L1 hard ER (`0.7894`) and conditional G3 (`1.8012`) above uniform, with strongest validation top-5 (`+0.2062 pp`); however L3 collision worsens to `0.0556`.

## Stage4 T5 result

| Mechanism | R@5 | R@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| G_uniform (native dynamic vocab) | 0.081463 | 0.101122 | 0.068170 | 0.074553 |
| G7 | 0.079889 | 0.100153 | 0.066840 | 0.073358 |
| G9 (best adaptive) | 0.081180 | 0.100315 | 0.067826 | 0.073987 |
| **G13** | **0.077507** | **0.096762** | **0.064972** | **0.071129** |

- G13 trails G9 by `-0.3552 pp` R@10, G_uniform by `-0.4360 pp`, and G3 by `-0.1211 pp`.
- G13 layer hits: L1 `22012` (first loss `2760`), L2 `5270`, L3 `3152`, full `2397`; L2|L1 `0.2394`, L3|L2 `0.5981`; checkpoint sha256 `3bba2215c0fd06f31fdb6911cb667d0af75b0567916c8f385bb8a4c2d6941435`.

## Verification

- Stage5 runtime suite: `45 passed` (`stage5_suite.log`); focused G13 tests `28 passed` (`tdd_green.log`).
- G13 candidate tree tests: `18 passed` (`tree_tests.log`).
- Stage3 RQ-VAE via MCP: run `stage2_35e1be78901d4ec79c42d14d80d75083`, SID sha256 `2610c343b98235df6b951ecf9b5aa9bb1a4b2f2e75eac7ce93ffabcac96d733d`.
- Stage5 collect bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G13_nonsupport_normalized_kl_rq/TIGER_2018_motifgraphsid_G_uniform_rq/f117b12d9897_615be08d3c01/collect.json`.

## Interpretation

- H161-1 refuted: non-support-only soft KL loses T5 badly (`R@10 0.096762`, `-0.3552 pp` vs G9) despite better coarse SID metrics (L1 distinct 49, conditional G3 1.801), showing coarse SID consolidation can conflict with full-sequence prediction.
- H161-2 supported: the globally averaged all-row KL anchor in G9 is necessary; both support-only (G12) and non-support-only (G13) anchors are inferior. Combined with G10/G11, four consecutive variants after G9 failed to improve over G9; the global G9 KL anchor remains the best adaptive mechanism.
