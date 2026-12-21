# Round 151 VERDICT

## Decision
- **REJECTED against the uniform-fusion target**: G3 R@10 0.097974 < G_uniform 0.101122 (Δ=-0.3149 pp, exact McNemar p=0.00998, bootstrap 95% CI [-0.5490, -0.0807] pp).
- G3 improved over prior random-init adaptive G (0.096359 → 0.097974, +0.1615 pp) but did not close the gap to uniform fusion.
- Initialization equivalence gates all passed: reconstructed uniform coords bitwise equal to frozen G_uniform target (`max_abs_diff=0.0`), initial adaptive coords bitwise equal (`max_abs_diff=0.0`), projection weights unchanged (`true`).
- H1 (projection-attention co-adaptation from random init is the primary cause): not supported as sole/main cause; warm-start with frozen projections only partially improved adaptive fusion.
- H2 (uniform-projection warm-start attention-only improvement over uniform): refuted for final T5 recommendation.
- H3 (continuous relation supervision / quantization alignment bottleneck): supported as the remaining explanation; validation target paired top10 improved (+0.1617 pp, p=0.00117) while SID/T5 R@10 worsened, and SID prefix sharing/conditional bits shifted unfavorably.

## Recorded evidence
- Target: `results/research/motifgraphsid/stage5_targets/rq2_G3_uniform_init_frozen_proj/` (`manifest.json`, `stats.json`); target sha256 `36782034d4c1beb14189610ff6ed0d8514e5f57a266b5c42d23f212f6ecf554b`; content_digest `88c4bebdc8710e6abdcfe1aaf9252e5b82df610e609f81e2eaeeab7887b34bb7`; repeat verification bitwise true.
- Candidate tree: `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G3_uniform_init_frozen_proj_rq`; tree tests 18 passed.
- Stage3 run: `stage2_85c72d5c44b3472189d9d941a819e18c`; SID sha256 `6faddf66c73fd713e3883669846724d1b4b601c089b32c4722448da1630f77b6`; Section-63 metrics JSON `results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_G3_uniform_init_frozen_proj_rq/stage2_metrics/6faddf66...json`.
- Stage4: `results/stage3_T5Train/TIGER_2018_motifgraphsid_G3_uniform_init_frozen_proj_rq/logs/Amazon_2018_Instruments/Dec-22-2026_02-37-27/test_final.json` sha256 `615e07fca74a2c3ce0ba3dfaf33a2a169ec2a13b078c74a06936730c749e09f2`; dynamic layout vocab/EOS 798/797; per-sample hits `TIGER_2018_motifgraphsid_G3_uniform_init_frozen_proj_rq_top10_hits.npz`; comparisons `stage4_round151_results.json`.
- Diagnostics: `round151_diagnostics.json` (structure, readout, SID prefix sharing, fusion weights/contributions/masking); Stage5 bundle `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_G3_uniform_init_frozen_proj_rq/TIGER_2018_motifgraphsid_G_uniform_rq/36782034d4c1_615be08d3c01/collect.json`.

## Knowledge increment and next round
- Exact uniform initialization + frozen projections is feasible and deterministic; it does not by itself yield a better SID/T5 model.
- Attention-only refinement slightly lowered relation loss (0.558290 → 0.555098) and improved validation paired top10 (+0.1617 pp), yet lowered SID L1 prefix sharing (fine 0.1648 vs 0.1820) and final T5 R@10.
- Next round hypothesis: constrain/regularize attention deviation from uniform (or change supervision toward prediction/quantization-aware local relations) rather than freezing projections alone. Any next experiment must preserve all immutable conditions and compare against frozen native dynamic `G_uniform` (R@10 0.101122), with validation-based selection and final test reported without test-set tuning.
