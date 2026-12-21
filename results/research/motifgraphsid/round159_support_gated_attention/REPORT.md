# Round 159 report: G11 support-gated attention

## Mechanism and target

- G11 keeps G9 configuration: G7 objective, uniform-init frozen projections, unit-weight attention KL anchor.
- Gates adaptive attention to relation-support rows only: 3,087 support rows use learned per-item attention; 6,826 non-support rows use uniform available-view weights exactly. KL penalty remains mean over all valid rows (non-support rows contribute zero).
- Target `rq2_G11_support_gated_attention`: sha256 `dfdfcbbfd233b1df91b80464a4320047814d5241a893a94813dfb770f78d143f`; digest `2dc44f7244a48a4a391c5f68a57713841be67b5b5947bbb192ca0e700f513e4c`; two independent MCP runs bitwise identical.
- Uniform init exact equal `true`; adaptive init exact equal `true`; projections unchanged `true`; KL initial `0.0`, final `0.0005353`; initial loss `1.24580173`, final `1.24296130`.
- Attention support means: P4 `0.328862`, K1,3 `0.330959`, C4 `0.340179`; support std P4 `0.014410`, K1,3 `0.023946`, C4 `0.016149`; scorer norms P4 `1.2367`, K1,3 `7.5837`, C4 `2.0928`.

## Structure, target and SID diagnostics

| Metric | G_uniform | G7 | G9 | G11 |
|---|---:|---:|---:|---:|
| Target effective rank | 27.3148 | 27.2971 | 27.4247 | **27.3964** |
| Valid JSD Pearson | 0.413085 | 0.416073 | 0.415097 | **0.415042** |
| Valid JSD Spearman | 0.387129 | — | 0.388765 | **0.387677** |
| Valid JSD top-10 overlap | 0.056903 | 0.056333 | 0.055980 | **0.056496** |
| Same-anchor valid hierarchy joint | 0.360547 | 0.363281 | 0.358203 | **0.357813** |
| Stage5 validation top-1 target hits delta | — | +0.2102 pp | +0.0323 pp | **+0.1132 pp, p=4.06e-05** |
| Stage5 validation top-5 target hits delta | — | +0.3517 pp | +0.1941 pp | **+0.3396 pp, p=1.25e-14** |
| Stage5 validation top-10 target hits delta | — | +0.2022 pp | -0.0081 pp | **+0.1455 pp, p=2.02e-03** |
| Target overlap@10 vs G_uniform | — | 0.809706 | 0.911409 | **0.928522** |
| L1 distinct codes | 52 | 59 | 54 | **53** |
| L2 distinct prefixes | 4072 | 4290 | 4235 | **4147** |
| L3 distinct triples | 9444 | 9414 | 9424 | **9404** |
| L3 collision | 0.048176 | 0.051199 | 0.050191 | **0.052207** |
| L1 hard ER | 0.796989 | 0.784071 | 0.796706 | **0.806233** |
| Conditional G3 bits | 1.758423 | 1.697174 | 1.686215 | **1.740522** |

- G11 recovers uniform-like L1 distinct (`53`), uniform-like conditional G3 (`1.7405`) and the strongest validation top-5 (`+0.3396 pp`), with target overlap@10 `0.9285`; however L1 hard ER worsens (`0.8062`) and L3 collision is worse than uniform (`0.0522`).

## Stage4 T5 result

| Mechanism | R@5 | R@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| G_uniform (native dynamic vocab) | 0.081463 | 0.101122 | 0.068170 | 0.074553 |
| G7 | 0.079889 | 0.100153 | 0.066840 | 0.073358 |
| G9 (best adaptive) | 0.081180 | 0.100315 | 0.067826 | 0.073987 |
| **G11 (support-gated)** | **0.079041** | **0.098014** | **0.066348** | **0.072467** |

- G11 trails G9 by `-0.2301 pp` R@10 and G_uniform by `-0.3108 pp`; it is slightly above G3 (`+0.0040 pp`).
- G11 layer hits: L1 `21765` (first loss `3007`), L2 `5283`, L3 `3185`, full `2428`; L2|L1 `0.2427`, L3|L2 `0.6029`; checkpoint sha256 `a1fab1419f15a7266a4ca9c07ab0c5ea3fc0ed951a6877947fe7c5da3b50fe9f`.

## Verification

- Stage5 runtime suite: `42 passed` (`stage5_suite.log`); focused G11 tests `25 passed` (`tdd_green.log`).
- G11 candidate tree tests: `18 passed` (`tree_tests.log`).
- Stage3 RQ-VAE via MCP: run `stage2_fa1107f3e1a04f9f91ec1db6d07a739e`, SID sha256 `33d2557b711b65dd6cbe4ebfc0ec427b5aad501d52e9cdd535f0011e5340bc77`.
- Stage5 collect bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G11_support_gated_attention_rq/TIGER_2018_motifgraphsid_G_uniform_rq/dfdfcbbfd233_615be08d3c01/collect.json`.

## Interpretation

- H159-1 refuted: removing adaptive attention from non-support rows does not improve test R@10; G11 drops to `0.098014` despite improved validation target hits and uniform-like L1 distinct/conditional G3. L1 hard ER and L3 collision worsen, and full-sequence hits fall (`2428` vs G9 `2485`).
- H159-2 supported: adaptive per-item attention on unsupervised non-support items is a necessary smoothing/generalization prior for downstream SID/T5.
- G11 also diluted the KL gradient on support rows because the KL mean includes 9,913 valid rows while non-support rows contribute zero; G9's KL is `0.0007717` over all rows vs G11 `0.0005353`. Next G12 will keep G9 per-item attention on all rows but normalize the unit-weight KL anchor over relation-support valid rows only, amplifying support regularization without penalizing non-support adaptation.
