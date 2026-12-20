# Round 143 Diagnosis and Contract

## Observed failure of previous mechanism
- Previous RQ3 exp3 formal results (same data/protocol) gave Stage3 R@10: A=0.0996286, B=0.0967625, C=0.0990231, D=0.0955918; neither required ordering held.
- Prior target geometry: hyperbolic B/D target effective ranks were 5.89/5.13 (top1 variance 0.327/0.384), far below Euclidean A/C (25.31/20.72; top1 variance 0.073/0.122). Across 106 existing MotifGraphSID targets, effective rank correlates +0.51 and top1 variance -0.62 with Stage3 R@10.
- Stage2 SID diagnostics of previous B/D also showed weak hierarchy usage: B L1 distinct 201, L1 hard ER 0.9090, conditional G3 0.740 bits; D L1 distinct 200, L1 hard ER 0.9125, G3 0.831 bits (A: 49, 0.7997, 1.628 bits).
- Stage4 MCP diagnostic on v122 vs v3 completed and saved under results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v122_hyperbolic_rq/...; direct Stage4 call on rq3mg_A_rq failed because its historical Stage2 metrics record lacked nested target_path (`stage4: metrics ... has no target_path`), so diagnosis used existing full STAGE3_RESULTS/layer_hits plus the v122 Stage4 bundle; no fabrication.

## Candidate root causes and competing explanations
- H1 (SUPPORTED by geometry stats): hyperbolic tangent-space collapse into a few dominant directions reduces representation capacity; low effective rank and high top1 variance hurt downstream SID hierarchy and Stage3 generalization.
- H2 (SUPPORTED by prior RQ2 report): multigranularity distance-order loss alone improves relation ordering metrics but is insufficient to lift downstream recommendation because it does not control spectral anisotropy; under isotropic geometry it can also interact with ranking optimization.
- H3 (REFUTED by quick probes): unit-normalizing the separate candidate table would fix hyperbolic ranking. Probe normalized-candidate B valid/test R@10 dropped to 0.0284/0.0235; tied candidate geometry dropped valid/test R@10 to ~0.06/0.05. Both discarded before formal training.

## Selected mechanism (frozen before formal runs)
Add the spectral isotropy penalty `L_iso = D * ||Z^T Z / N - I / D||_F^2` on the valid unit-norm 32-d fused tangent coordinates with fixed unit weight 1.0 to the structure-target objective. This directly targets H1 without changing data, seeds, model size, geometry variable definitions, relation label source (train only), or Stage2/Stage3 protocols. C/D also retain the existing train-only multigranularity distance-order loss. A remains the fixed reused baseline from RQ3 exp3 (owner instruction: do not rerun A).

## Six pretraining questions
1. Which specific problem? Hyperbolic target tangent anisotropy/effective-rank collapse of B/D, and insufficient downstream hierarchy in SID.
2. Evidence? B/D effrank 5.89/5.13 vs A/C 25.31/20.72; high L1 hard ER and low conditional G3; quantitative correlation across 106 targets (effrank r=+0.51, top1 variance r=-0.62).
3. Why can new mechanism affect it? The Gram-matrix penalty has zero value only for an isotropic tight frame, directly penalizes dominant covariance directions; it is differentiable in the same fused coordinates exported as fixed structure targets.
4. Difference from previous failed mechanisms? Previous relation-only ordering did not control covariance spectrum; radial free-norm experiments saturated and collapsed; this mechanism is scale-free and geometry-agnostic.
5. Metrics to judge resolution? Target effective rank/mean pairwise cosine/top1 variance; Stage2 L1 hard ER, conditional G3, collision; formal Stage3 R@10 ordering vs fixed A.
6. New knowledge if it still fails? Whether isotropy regularization improves hyperbolic ranking geometry while harming or failing to improve discrete SID hierarchy, separating geometric expressivity from quantization effects.
