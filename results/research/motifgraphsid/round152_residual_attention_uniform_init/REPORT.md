# Round 152 report: G4 residual attention anchored at uniform

## Result

| Mechanism | R@5 | R@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| G_uniform (dynamic vocab, reference) | 0.081463 | 0.101122 | 0.068170 | 0.074553 |
| G3 (uniform init, frozen projections) | — | 0.097974 | — | — |
| **G4 (G3 + residual alpha=0.5)** | **0.076377** | **0.095592** | **0.063894** | **0.070058** |

G4 is below G3 by 0.2382 pp R@10 and below G_uniform by 0.5530 pp R@10. The residual uniform anchor did not recover the uniform baseline.

## Target and fusion diagnostics

- Target binding: `rq2_G4_residual_uniform_init_frozen_proj`; sha256 `09ec303f8aa4a3143aef8d38ebd7f40ac0625b0ad401eff93593da6b10cc8c89`; content digest `2d197364e718db3f3f63383c24ae275133771e52eba02775e39c7e4159f994db`.
- Repeat verification: two independent Stage2 MCP target runs bitwise identical (`arrays_equal=true`, `target_sha256_equal=true`, `content_digest_equal=true`).
- Warm-start checks: uniform reference max abs diff `0.0`; adaptive initialization max abs diff `0.0`; projection weights unchanged (`true`).
- Relation loss: uniform ref `0.5582904632`; G3 final `0.5550984694`; G4 final `0.5552745141`.
- Effective attention means: uniform `0.3333/0.3333/0.3333`; G3 `P4 0.3517 / K1,3 0.3271 / C4 0.3212`; G4 `P4 0.3626 / K1,3 0.3120 / C4 0.3254`.
- G4 scorer norms grew (`P4 3.406 / K1,3 9.914 / C4 5.176`) vs G3 (`1.723 / 7.693 / 2.773`), so the residual blend did not produce a smaller effective attention deviation than G3; it produced a larger one.

## Structure and SID diagnostics

| Metric | G_uniform | G3 | G4 |
|---|---:|---:|---:|
| Target effective rank | 27.3148 | 27.4980 | 27.5084 |
| Valid JSD Pearson | 0.413085 | 0.415918 | 0.415872 |
| Valid JSD top-10 overlap | 0.056903 | 0.056387 | 0.056279 |
| Same-anchor valid hierarchy joint | 0.360547 | 0.364063 | 0.364063 |
| L1 distinct codes | 52 | 57 | 58 |
| L2 distinct prefixes | 4072 | 4314 | 4185 |
| L3 collision | 0.048176 | 0.047571 | 0.049889 |
| L1 hard ER | 0.796989 | 0.790287 | 0.805870 |
| Conditional G3 bits | 1.758423 | 1.664796 | 1.704174 |

G4 improves target-level validation JSD correlation and top-k validation target hits vs uniform (Stage5 paired validation top-10 hit delta `+0.1617 pp`, p=`0.00137`; top-5 `+0.3194 pp`, p=`9.85e-12`), but L1 hard ER worsens from `0.796989` to `0.805870`, L3 collision worsens from `0.048176` to `0.049889`, and downstream test R@10 falls by `0.5530 pp`. Target-level gains are not preserved through SID/T5.

## Verification

- Stage5 runtime suite: `29 passed` (`stage5_suite.log`).
- G4 tree tests: `18 passed` (`tree_tests.log`).
- Stage3 RQ-VAE via MCP: run `stage2_f0dc117cbec944daac66442e3cf63f7e`, 4-card 1000 epochs, SID sha256 `e82906607bf32d8005e3f78b9cc9395ae33ed523267cb6f392d825fcf3d61595`.
- Stage4 T5 via MCP: 4-card 150 epochs, count-only result (policy), checkpoint sha256 `c21be60a413a8e98ffd66215921bd143917c7568ea61f4a6c03d5daa69d4b49c`; `test_final.json` committed evidence path in `stage4_round152_results.json`.
- Stage5 collect diagnostics bundle written under `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G4_residual_uniform_init_frozen_proj_rq/.../collect.json`.

## Conclusion

H152-1 is refuted: `alpha=0.5` residual uniform anchoring does not recover uniform and is worse than G3. H152-2 is supported: adaptive fusion optimizing global continuous JSD similarity remains misaligned with coarse SID sharing and T5 test recommendation even when it improves validation target top-k hits. Next round should test whether unfreezing projections with uniform initialization (joint co-adaptation, G5) removes the frozen-projection mismatch, keeping all other settings identical.
