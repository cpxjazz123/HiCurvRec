## Issue #1206 follow-up complete: G_full and G native dynamic Stage4 results added

Owner follow-up requested native dynamic-vocabulary Stage4 T5 for `G_full` and `G` (reusing existing Stage2 targets and Stage3 SIDs; no Stage2/Stage3 retraining). Both completed; `G_uniform` reuses its existing native 791/790 result. All 7 arms are now in the same native-dynamic-vocabulary main table:

| Arm | vocab/EOS | R@5 | R@10 | NDCG@5 | NDCG@10 | full hits |
|---|---:|---:|---:|---:|---:|---:|
| G_uniform (existing native reused) | 791/790 | 0.0815 | 0.1011 | 0.0682 | 0.0746 | 2505 |
| G_full (new native dynamic) | 790/789 | 0.0771 | 0.0966 | 0.0642 | 0.0705 | 2394 |
| G (new native dynamic) | 784/783 | 0.0774 | 0.0964 | 0.0660 | 0.0721 | 2387 |
| G1_uniform | 793/792 | 0.0759 | 0.0942 | 0.0628 | 0.0687 | 2334 |
| G1 | 782/781 | 0.0754 | 0.0940 | 0.0633 | 0.0693 | 2329 |
| G2 | 791/790 | 0.0756 | 0.0951 | 0.0644 | 0.0707 | 2357 |
| G1_G2 | 786/785 | 0.0761 | 0.0944 | 0.0628 | 0.0687 | 2339 |

- Same-protocol dynamic controls: `G_uniform vs G_full` ΔR@10=+0.4481 pp (p=0.000298); `G_uniform vs G` ΔR@10=+0.4763 pp (p=8.28e-05); `G vs G_full` ΔR@10=-0.0283 pp (p=0.843). All four new arms remain below all three native controls; `G2` is highest new arm (0.0951) but below `G_uniform` by 0.5974 pp (p=5.88e-07).
- Per-sample Top-10 hit arrays regenerated for all 7 arms from native dynamic predictions (G_full/G newly dumped; G_uniform existing native array reused), with exact McNemar + bootstrap 95% CIs.
- Evidence: `results/research/rq2_continuous_fusion/REPORT.md` (sha256 `b079f411...`), `RESULTS.json` (sha256 `cea32b27...`), `stage4_results.json`, `per_sample_summary.json`; acceptance ledger updated in `results/research/issue1206/VERDICT.md`. Old fixed 791/793 results remain historical only and are not mixed into the dynamic main table.
