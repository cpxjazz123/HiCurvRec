# Round 153 report: G5 uniform-initialized joint projection-attention co-adaptation

## Mechanism and target

- G5 replays the G_uniform projection phase bitwise, verifies adaptive initialization at the uniform coordinates (`max_abs_diff=0.0`), then unfreezes projections together with attention scorers (`freeze_projections=False`).
- Target: `rq2_G5_uniform_init_joint_coadaptation`; sha256 `b93d087f7ca75f84ee82b07ef80d66c3504d28850cd0b6526fda226b84c3fea8`; content_digest `db8ae54b67af260c9fdb470a9ccfc06ff20bd84f4a2fba45270fb46668c6295a`.
- Two independent Stage2 MCP target runs bitwise identical (`arrays_equal=true`, `target_sha256_equal=true`, `content_digest_equal=true`).
- Uniform replay final loss `0.5582905`; G5 initial loss `0.5580352`; G5 final loss `0.5260629`.
- Effective attention means: `C4 0.468799`, `K1,3 0.285019`, `P4 0.246182` (uniform `1/3` each).
- Projection norms after joint training: `C4 37.908`, `K1,3 6.608`, `P4 6.493` (uniform frozen projections: `18.145 / 5.765 / 6.264`).

## Structure and SID diagnostics

| Metric | G_uniform | G3 | G4 | G5 |
|---|---:|---:|---:|---:|
| Target effective rank | 27.3148 | 27.4980 | 27.5084 | 27.8508 |
| Valid JSD Pearson | 0.413085 | 0.415918 | 0.415872 | 0.444075 |
| Valid JSD top-10 overlap | 0.056903 | 0.056387 | 0.056279 | 0.057364 |
| Same-anchor valid hierarchy joint | 0.360547 | 0.364063 | 0.364063 | 0.369531 |
| L1 distinct codes | 52 | 57 | 58 | 83 |
| L2 distinct prefixes | 4072 | 4314 | 4185 | 5525 |
| L3 collision | 0.048176 | 0.047571 | 0.049889 | 0.032151 |
| L1 hard ER | 0.796989 | 0.790287 | 0.805870 | 0.854594 |
| Conditional G3 bits | 1.758423 | 1.664796 | 1.704174 | 1.179679 |

- Stage5 validation paired target top-10 hits vs G_uniform: candidate 1377 vs 529, delta `+3.4285 pp`, McNemar p=`1.62e-104`, bootstrap 95% CI `[3.1172, 3.7237]` pp.
- Stage5 top-5 delta `+2.6320 pp`, p=`2.40e-92`; top-1 delta `+1.0269 pp`, p=`2.18e-40`.
- Target neighbor overlap at top-10 vs G_uniform: `0.326164` (only 32.6% shared top-10 neighbors), indicating much stronger local geometry drift than G4 (`0.820712`).

## Stage4 T5 result

| Mechanism | R@5 | R@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| G_uniform (native dynamic vocab) | 0.081463 | 0.101122 | 0.068170 | 0.074553 |
| G3 (uniform init, frozen projections) | 0.079566 | 0.097974 | 0.066530 | 0.072432 |
| G4 (G3 + residual alpha=0.5) | 0.076377 | 0.095592 | 0.063894 | 0.070058 |
| **G5 (uniform init, joint co-adaptation)** | **0.073712** | **0.092645** | **0.061409** | **0.067480** |

- Variant: `TIGER_2018_motifgraphsid_G5_uniform_init_joint_coadaptation_rq`; 4-card 150 epochs, count-only result per MCP policy; checkpoint sha256 `8ee1384c124fa23b8ae227629ec494bfc4c0ee8f2cca269dc2bc041fa8716072`.
- G5 is below G_uniform by `0.8477 pp` R@10 and below G3 by `0.5329 pp` R@10.
- G5 layer hits: L1 19250 (first loss 5522), L2 4664, L3 2978, full 2295; L2|L1 `0.2423`, L3|L2 `0.6385`.

## Verification

- Stage5 runtime suite: `30 passed` (`stage5_suite.log`).
- G5 tree tests: `18 passed` (`tree_tests.log`).
- Stage3 RQ-VAE via MCP: run `stage2_6ba597b5cbe14c6cb6acf40939e05611`, 4-card 1000 epochs, SID sha256 `ccf9b96215d3c36d25fc7143e7c5530fc1f5c7b446a01dc32dca8785d632e9bf`.
- Stage5 collect bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G5_uniform_init_joint_coadaptation_rq/TIGER_2018_motifgraphsid_G_uniform_rq/b93d087f7ca7_615be08d3c01/collect.json`.

## Interpretation

- H153-1 is refuted: unfreezing projections during uniform-initialized co-adaptation does not recover coarse SID sharing or T5; it increases relation-target fit and Stage5 validation target hits while further degrading SID L1 hard ER (`0.796989 -> 0.854594`) and test R@10 (`0.101122 -> 0.092645`).
- H153-2 is supported: across G3/G4/G5, improving global continuous JSD correlation (Pearson `0.4131 -> 0.4159 -> 0.4159 -> 0.4441`) and validation target top-k hits tracks worsening L1 prefix hierarchy and T5 R@10 (`0.101122 -> 0.097974 -> 0.095592 -> 0.092645`). Continuous relation fitting is misaligned with downstream SID quantization/T5.
- Decision: reject G5; no adaptive-fusion variant in Rounds 151-153 exceeds the frozen G_uniform baseline (`0.101122`). Pause blind tuning and report the bottleneck. Next research direction must target local neighborhood/coarse-SID preservation rather than stronger global correlation fit.
