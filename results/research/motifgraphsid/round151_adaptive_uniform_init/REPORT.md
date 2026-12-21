# Round 151: G3 uniform-initialized frozen-projection adaptive fusion

## 1. Research question and hypothesis

Adaptive multi-view fusion currently has lower full-pair continuous JSD correlation loss than uniform fusion (`G_uniform` final loss 0.55829 vs G3 / prior adaptive variants), but final Stage4 R@10 is lower than uniform fusion (0.101122). This round tests whether **projection-attention co-adaptation from random initialization** is the primary bottleneck.

Round 151 mechanism (`G3`):
- Deterministically reconstruct the trained `G_uniform` projection matrices from the frozen `rq2_G_uniform` target setup; verify reconstruction is bitwise identical to the frozen target.
- Initialize adaptive attention with zero scorer weights (exact equal weights) and inherit those projections.
- Verify initial adaptive coordinates are bitwise identical to `G_uniform` (`max_abs_diff=0.0`).
- Freeze projection matrices; train only attention scorers with the same continuous full-pair JSD Pearson supervision, AdamW lr=1e-3/wd=1e-4, 500 epochs × 13 updates = 6500 updates, seed 42, clip 1.0.
- Euclidean only; same views P4/K1,3/C4, 32D; RQ-VAE/T5 contracts unchanged; dynamic vocabulary per SID.

## 2. Initialization gates and fusion diagnostics

- `uniform_reference_exact_equal=true`, `uniform_reference_coords_max_abs_diff=0.0`
- `adaptive_init_exact_equal=true`, `adaptive_init_coords_max_abs_diff=0.0`
- `projection_weights_unchanged=true`
- uniform reference final loss 0.5582904632; initial adaptive loss 0.5584441423; G3 final loss 0.5550984694 (small reduction 0.0032).
- Projection norms identical before/after (frozen): P4 6.264, K1,3 5.765, C4 18.145.
- Scorer weight norms after training: P4 1.723, K1,3 7.693, C4 2.773.
- Attention mean weights on valid rows: P4 0.3517, K1,3 0.3271, C4 0.3212 (uniform baseline 0.3413/0.3411/0.3175).
- Weighted vector contribution share: P4 0.4232, K1,3 0.3175, C4 0.2593; masking relation-loss deltas P4 0.1276, K1,3 0.1165, C4 0.0685.
- Target: sha256 `36782034d4c1beb14189610ff6ed0d8514e5f57a266b5c42d23f212f6ecf554b`, content_digest `88c4bebdc8710e6abdcfe1aaf9252e5b82df610e609f81e2eaeeab7887b34bb7`; two independent Stage2 MCP builds bitwise identical.

## 3. Structural fidelity and SID organization

| Metric | G3 | G_uniform |
|---|---:|---:|
| target effective rank | 27.498 | 27.315 |
| valid Pearson (target vs JSD) | 0.4159 | 0.4131 |
| valid Spearman | 0.3889 | 0.3871 |
| valid JSD top-10 neighbor overlap | 0.05639 | 0.05690 |
| same-anchor valid joint hierarchy order | 0.3641 | 0.3605 |
| same-anchor test joint hierarchy order | 0.3453 | 0.3449 |
| readout valid Pearson | 0.2756 | 0.2755 |
| readout valid top-10 overlap | 0.02764 | 0.02647 |
| SID L1 distinct / L2 prefixes / L3 triples | 57 / 4314 / 9450 | 52 / 4072 / 9444 |
| SID L3 collision | 0.047571 | 0.048176 |
| SID L1 hard ER | 0.790287 | 0.796989 |
| conditional G3 bits | 1.6648 | 1.7584 |
| valid prefix fine L1 / L3 | 0.1648 / 0.00156 | 0.1820 / 0.00156 |
| valid prefix coarse L1 / inter L1 | 0.1012 / 0.0309 | 0.1133 / 0.0340 |
| raw SID max col4 / max token | 794 / 795 | 787 / 788 |

Structure/SID diagnostics are in `round151_diagnostics.json`; Stage3 run `stage2_85c72d5c44b3472189d9d941a819e18c`, SID sha256 `6faddf66c73fd713e3883669846724d1b4b601c089b32c4722448da1630f77b6`; Section-63 metrics written before Stage4 in `results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_G3_uniform_init_frozen_proj_rq/stage2_metrics/6faddf66...json`.

## 4. Stage4 T5 recommendation and paired comparison

Dynamic vocabulary layout: G3 `vocab/EOS=798/797` (raw max 794); native `G_uniform` `791/790`.

| Group | R@5 | R@10 | NDCG@5 | NDCG@10 | full hits |
|---|---:|---:|---:|---:|---:|
| G_uniform (native dynamic) | 0.081463 | 0.101122 | 0.068170 | 0.074553 | 2505 |
| **G3** | **0.079566** | **0.097974** | **0.066530** | **0.072432** | **2427** |

Paired R@10 (24,772 test events): G3 vs G_uniform Δ=-0.3149 pp, exact McNemar p=0.00998, bootstrap 95% CI [-0.5490, -0.0807] pp; G3-only hits 408, G_uniform-only hits 486.

G3 Stage4 layer hits: L1 21186, L2 5161, L3 3153, full 2427; `L2|L1` 0.2436, `L3|L2` 0.6109. Test_final sha256 `615e07fca74a2c3ce0ba3dfaf33a2a169ec2a13b078c74a06936730c749e09f2` (`stage4_round151_results.json` records the full path/hash).

## 5. Stage5 diagnostics vs G_uniform

- validation paired: top1 +0.2102 pp (p=1.00e-09), top5 +0.3396 pp (p=9.93e-13), top10 +0.1617 pp (p=0.00117).
- target geometry overlap@10 vs G_uniform 0.8228; valid mask agreement 1.0.
- SID bucket migration same fractions: L1 0.3028, L2 0.00776, L3 0.000101.
- Stage5 validation-paired structural signal is positive, but final T5 R@10 is negative: again structural validation improvement does not translate to final generative recommendation.

## 6. Conclusion

Warm-starting from the exact trained uniform model and freezing projections **does not make adaptive attention outperform uniform fusion**; it improves over the prior random-init adaptive G (`0.096359` → `0.097974`, +0.1615 pp) but remains significantly below `G_uniform` (`0.101122`).

Thus projection-attention co-adaptation / random initialization contributes only part of the gap and is not the main bottleneck. The remaining gap is consistent with H3: under the same global continuous relation objective, adaptive attention changes SID organization and hurts SID/T5 transfer even when projections are fixed and validation target pairing improves.

Next iteration should therefore target the supervision/quantization alignment or restrict attention learning (e.g., regularize attention deviation toward uniform, or use local/multi-granularity supervision instead of unconstrained global correlation) rather than reinitializing projections. No test-set-driven tuning was performed; all results including negative outcome are retained.
