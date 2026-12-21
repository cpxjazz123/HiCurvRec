# Round 160 report: G12 support-normalized KL anchor

## Mechanism and target

- G12 keeps G9 configuration: per-item adaptive attention on all items, uniform-init frozen projections, G7 objective.
- Changes KL anchor normalization only: unit-weight KL(uniform_available || attention_i) averaged over relation-support valid rows (3,087) instead of all 9,913 valid rows.
- Target `rq2_G12_support_normalized_kl_v2`: sha256 `1b9e9b4a81bb8697b33594438f96c6d8363d9f1597512295e4266ce557cddc19`; digest `a47cd5c85a800d623f10aa62eaa4705f1db2d964250366b11c5bc6289990b051`; two independent MCP runs bitwise identical.
- Uniform init exact equal `true`; adaptive init exact equal `true`; projections unchanged `true`; support_gated_attention `false`; KL initial `0.0`, final `0.00071732`; initial loss `1.24582688`, final `1.24369988`.
- Attention means: valid P4 `0.347963`, K1,3 `0.331552`, C4 `0.320486`; support means P4 `0.330540`, K1,3 `0.332670`, C4 `0.336790`; non-support std P4 `0.048697`, K1,3 `0.044082`, C4 `0.086125`; scorer norms P4 `0.9047`, K1,3 `7.5263`, C4 `1.2240`.
- Implementation bug caught and fixed before training: first G12 generation accidentally passed the support mask to `Stage5ViewFusion` (gating non-support rows); regression test `test_g12_training_metadata_support_only_kl_and_deterministic` now asserts non-support attention std > 0. Erroneous pre-fix target removed; corrected target is `_v2`.

## Structure, target and SID diagnostics

| Metric | G_uniform | G7 | G9 | G12 |
|---|---:|---:|---:|---:|
| Target effective rank | 27.3148 | 27.2971 | 27.4247 | **27.3852** |
| Valid JSD Pearson | 0.413085 | 0.416073 | 0.415097 | **0.415419** |
| Valid JSD Spearman | 0.387129 | — | 0.388765 | **0.388594** |
| Valid JSD top-10 overlap | 0.056903 | 0.056333 | 0.055980 | **0.056740** |
| Same-anchor valid hierarchy joint | 0.360547 | 0.363281 | 0.358203 | **0.356641** |
| Stage5 validation top-1 target hits delta | — | +0.2102 pp | +0.0323 pp | **+0.0970 pp, p=1.93e-05** |
| Stage5 validation top-5 target hits delta | — | +0.3517 pp | +0.1941 pp | **+0.3234 pp, p=9.68e-14** |
| Stage5 validation top-10 target hits delta | — | +0.2022 pp | -0.0081 pp | **+0.1496 pp, p=6.41e-04** |
| Target overlap@10 vs G_uniform | — | 0.809706 | 0.911409 | **0.891433** |
| L1 distinct codes | 52 | 59 | 54 | **56** |
| L2 distinct prefixes | 4072 | 4290 | 4235 | **4353** |
| L3 distinct triples | 9444 | 9414 | 9424 | **9444** |
| L3 collision | 0.048176 | 0.051199 | 0.050191 | **0.048176** |
| L1 hard ER | 0.796989 | 0.784071 | 0.796706 | **0.809664** |
| Conditional G3 bits | 1.758423 | 1.697174 | 1.686215 | **1.666242** |

- G12 matches G_uniform's L3 collision exactly (`0.04817577`) and has strong validation target hits, but L1 hard ER worsens (`0.8097`), conditional G3 drops (`1.6662`), and L1 distinct rises to `56`.

## Stage4 T5 result

| Mechanism | R@5 | R@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| G_uniform (native dynamic vocab) | 0.081463 | 0.101122 | 0.068170 | 0.074553 |
| G7 | 0.079889 | 0.100153 | 0.066840 | 0.073358 |
| G9 (best adaptive) | 0.081180 | 0.100315 | 0.067826 | 0.073987 |
| G11 | 0.079041 | 0.098014 | 0.066348 | 0.072467 |
| **G12** | **0.079727** | **0.098296** | **0.067362** | **0.073342** |

- G12 trails G9 by `-0.2019 pp` R@10 and G_uniform by `-0.2826 pp`; it is above G3 (`+0.0323 pp`).
- G12 layer hits: L1 `21173` (first loss `3599`), L2 `4964`, L3 `3214`, full `2435`; L2|L1 `0.2344`, L3|L2 `0.6475`; checkpoint sha256 `e92e977dd0e720add0ee928c058ad0152f8cba2a8f67d222d363ffbee5957432`.

## Verification

- Stage5 runtime suite: `44 passed` (`stage5_suite.log`); focused G12 tests `27 passed` (`tdd_green.log`); regression red confirmed (`tdd_regression_red.log`).
- G12 candidate tree tests: `18 passed` (`tree_tests.log`).
- Stage3 RQ-VAE via MCP: run `stage2_b3020ac622af46089ca5adc7367c7f9c`, SID sha256 `066b3210e3cffa14097de97dbdcfaef3fc02315465dfb33bfa9cbe3e98d6f5ed`.
- Stage5 collect bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G12_support_normalized_kl_rq/TIGER_2018_motifgraphsid_G_uniform_rq/1b9e9b4a81bb_615be08d3c01/collect.json`.

## Interpretation

- H160-1 refuted: strengthening KL on relation-support rows does not improve test R@10; G12 drops to `0.098296` (`-0.2019 pp` vs G9), with worse L1 hard ER and conditional G3. Non-support adaptation remains intact (test confirmed), so the drop is not from accidental gating.
- H160-2 supported: support-row anchor strength is not the limiting factor; the remaining gap is not caused by diluted support KL. Together G11 (hard uniform non-support) and G12 (strong support anchor) show neither uniformizing non-support nor over-anchoring support helps; G9's global soft anchor across all rows remains best.
- Next G13: soft KL anchor on non-support rows only (support rows learn freely; non-support rows get soft uniform anchor without hard gating), testing whether support rows need full relation freedom while non-support rows need soft smoothing.
