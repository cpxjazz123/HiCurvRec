# Round 154 report: G6 local top-10 JSD neighbor preservation

## Mechanism and target

- G6 keeps exact G_uniform replay initialization (`max_abs_diff=0.0`), frozen projections, attention-only training; phase 2 replaces global full-pair Pearson correlation with a train-only local top-10 JSD neighbor listwise contrastive loss over the 3087 support items (unit cosine logits, temperature 1.0, deterministic row top-10 positives, all other support items as denominator, self excluded).
- Target: `rq2_G6_local_top10_neighbor_contrastive`; sha256 `ea34186ccaaa379911c54ebae8687271595eab7b2e66e27e7ec60c9c730f535b`; content_digest `6759d0bd961d9b66d2e566451d489fe816f026adfd1f9f94df3ea0c538609f99`.
- Two independent Stage2 MCP target runs bitwise identical (`arrays_equal=true`, `target_sha256_equal=true`, `content_digest_equal=true`).
- Uniform replay final loss `0.5582905`; G6 local initial loss `5.5234951`; final loss `5.4123149`.
- Effective attention means: `C4 0.745692`, `K1,3 0.053938`, `P4 0.200370`; scorer norms `C4 5.470 / K1,3 7.817 / P4 7.959`; projection norms unchanged from G_uniform (`18.145 / 5.765 / 6.264`).

## Structure and SID diagnostics

| Metric | G_uniform | G3 | G4 | G5 | G6 |
|---|---:|---:|---:|---:|---:|
| Target effective rank | 27.3148 | 27.4980 | 27.5084 | 27.8508 | 8.5281 |
| Valid JSD Pearson | 0.413085 | 0.415918 | 0.415872 | 0.444075 | 0.250466 |
| Valid JSD top-10 overlap | 0.056903 | 0.056387 | 0.056279 | 0.057364 | 0.040385 |
| Same-anchor valid hierarchy joint | 0.360547 | 0.364063 | 0.364063 | 0.369531 | 0.316016 |
| L1 distinct codes | 52 | 57 | 58 | 83 | 109 |
| L2 distinct prefixes | 4072 | 4314 | 4185 | 5525 | 6005 |
| L3 collision | 0.048176 | 0.047571 | 0.049889 | 0.032151 | 0.032151 |
| L1 hard ER | 0.796989 | 0.790287 | 0.805870 | 0.854594 | 0.875464 |
| Conditional G3 bits | 1.758423 | 1.664796 | 1.704174 | 1.179679 | 1.045084 |

- Stage5 validation paired target top-10 hits vs G_uniform: candidate 995 vs 529, delta `+1.8840 pp`, McNemar p=`4.69e-38`; top-5 `+0.8490 pp`, p=`3.79e-17`; top-1 `+0.7197 pp`, p=`7.04e-28`.
- Target neighbor overlap at top-10 vs G_uniform: `0.137311`, worse drift than G5 (`0.326164`), consistent with attention collapse toward C4 (`0.7457`) and target effective rank collapse (`27.31 -> 8.53`).

## Stage4 T5 result

| Mechanism | R@5 | R@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| G_uniform (native dynamic vocab) | 0.081463 | 0.101122 | 0.068170 | 0.074553 |
| G3 (uniform init, frozen projections, global JSD) | 0.079566 | 0.097974 | 0.066530 | 0.072432 |
| G4 (G3 + residual alpha=0.5) | 0.076377 | 0.095592 | 0.063894 | 0.070058 |
| G5 (uniform init, joint co-adaptation) | 0.073712 | 0.092645 | 0.061409 | 0.067480 |
| **G6 (uniform init, frozen projections, local top-10)** | **0.078920** | **0.096964** | **0.066808** | **0.072604** |

- Variant: `TIGER_2018_motifgraphsid_G6_local_top10_neighbor_rq`; 4-card 150 epochs, count-only result per MCP policy; checkpoint sha256 `c6c455d2455e8f2442b0864f4316bbbc929f60d35224cf03bffb765ae923ed14`.
- G6 is below G_uniform by `0.4158 pp` R@10; vs G3 it is `-0.1009 pp` R@10 but `+0.0278/+0.0171 pp` NDCG@5/10.
- G6 layer hits: L1 16601 (first loss 8171), L2 4081, L3 3058, full 2402; L2|L1 `0.2458`, L3|L2 `0.7493`.

## Verification

- Stage5 runtime suite: `32 passed` (`stage5_suite.log`).
- G6 tree tests: `18 passed` (`tree_tests.log`).
- Stage3 RQ-VAE via MCP: run `stage2_cbc5dbd0f73142e1a2fd659cce02aa13`, 4-card 1000 epochs, SID sha256 `548fd384121be0d8a93117d4b995b5cd6deec9404964b5ffaf9671eaf7c1a26c`.
- Stage5 collect bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G6_local_top10_neighbor_rq/TIGER_2018_motifgraphsid_G_uniform_rq/ea34186ccaaa_615be08d3c01/collect.json`.

## Interpretation

- H154-1 is refuted: local top-10 neighbor contrastive supervision on frozen uniform projections does not recover uniform or G3 R@10 (`0.096964` vs G3 `0.097974`, uniform `0.101122`), despite recovering some R@10 relative to G5 (`0.092645`).
- Pure local contrastive loss collapsed target geometry: effective rank `27.31 -> 8.53`, valid Pearson `0.4131 -> 0.2505`, valid top-10 overlap `0.0569 -> 0.0404`, attention dominated by C4 (`0.7457`), and L1 coarse SID Hard ER worsened `0.796989 -> 0.875464`.
- Yet G6 validation target top-10 hits vs G_uniform remained strongly positive (`+1.8840 pp`, p=`4.69e-38`) while test R@10 remained `-0.4158 pp` below uniform. Target-level hit/pair diagnostics are not a reliable proxy for SID/T5; local plus global supervision balance is needed.
- Decision: reject G6. Next hypothesis (G7): combine normalized global full-pair JSD correlation (G3) and local top-10 neighbor contrastive objective (G6) with fixed equal normalized weights, same uniform init/frozen projections, to prevent target geometry collapse while preserving local neighborhood alignment.
