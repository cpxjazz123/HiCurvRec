## Issue #1206 progress: four new arms Stage4 complete under native dynamic vocabulary; negative final-T5 outcome

Per the updated issue scope, only the four new arms were trained in Stage4 T5 (150 epochs, beam=20, deterministic). `G_full`, `G_uniform`, `G` were not retrained. Dynamic vocab per arm from its own SID:

| Arm | vocab/EOS | R@5 | R@10 | NDCG@5 | NDCG@10 | full hits | test_final sha256(prefix) |
|---|---:|---:|---:|---:|---:|---:|---|
| G_uniform (existing native 791/790 reused) | 791/790 | 0.0815 | 0.1011 | 0.0682 | 0.0746 | 2505 | fc01b283 |
| G1_uniform | 793/792 | 0.0759 | 0.0942 | 0.0628 | 0.0687 | 2334 | bebc1ef2 |
| G1 | 782/781 | 0.0754 | 0.0940 | 0.0633 | 0.0693 | 2329 | 572de045 |
| G2 | 791/790 | 0.0756 | 0.0951 | 0.0644 | 0.0707 | 2357 | 18d457aa |
| G1_G2 | 786/785 | 0.0761 | 0.0944 | 0.0628 | 0.0687 | 2339 | 5a32e629 |
| G_full (fixed 791 reference, native dynamic missing) | 791/790 | 0.0800 | 0.1000 | 0.0672 | 0.0736 | 2477 | e7605f7c |
| G (fixed 791 reference, native dynamic missing) | 791/790 | 0.0790 | 0.0972 | 0.0668 | 0.0726 | 2408 | c802fd7e |

- All four new arms are significantly below same-protocol `G_uniform` on R@10 (McNemar exact p < 0.05); `G1 vs G1_uniform` and `G1_G2 vs G1/G2` differences are not significant. No retuning or extra training was performed.
- Stage5 validation-paired top10 showed positive structure-level deltas for `G1_uniform/G1/G2 vs G_uniform`, but these did not transfer to final T5 R@10; documented explicitly in the report.
- Per-sample Top-10 hit arrays saved for all 7 arms (`per_sample/*.npz`, 24,772 events each), with paired exact McNemar and bootstrap 95% CIs in `stage4_results.json` / `REPORT.md`.
- Evidence: `results/research/rq2_continuous_fusion/REPORT.md` (sha256 `6ed74c85...`), `RESULTS.json` (sha256 `95456cc3...`), `stage4_results.json`, `per_sample_summary.json`; acceptance ledger in `results/research/issue1206/VERDICT.md`.
- Close preflight: required training/tests complete; infra fingerprint 104/105 unchanged (only owner-directed `CLAUDE.md` dynamic-vocabulary rule update from commit `5decd1de0`); no unfinished required task.
