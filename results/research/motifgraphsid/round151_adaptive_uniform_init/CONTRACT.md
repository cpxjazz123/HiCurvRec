# Round 151 contract: G3 uniform-initialized frozen-projection adaptive fusion

## Mechanism
- Start from the deterministic trained `G_uniform` model's projection matrices.
- Set all attention scorer weights/biases to zero so initial masked weights are exactly equal over available views.
- Verify:
  1. reconstructed uniform coordinates are bitwise identical to frozen `rq2_G_uniform/target.npz`;
  2. initial adaptive coordinates (zero scorers, inherited projections) are bitwise identical to the uniform coordinates.
- Freeze all projection matrices; train only attention scorer parameters with the same continuous full-pair JSD Pearson correlation supervision, AdamW lr=1e-3/wd=1e-4, 500 epochs x 13 updates, seed 42, gradient clip 1.0.
- Euclidean only; same views P4/K1,3/C4, 32-dimensional coordinates, RQ-VAE/T5 contracts unchanged; dynamic vocabulary per SID.

## Target
- MCP target spec: `G3`
- Name: `rq2_G3_uniform_init_frozen_proj`
- Target dir: `results/research/motifgraphsid/stage5_targets/rq2_G3_uniform_init_frozen_proj/`
- Target sha256: `36782034d4c1beb14189610ff6ed0d8514e5f57a266b5c42d23f212f6ecf554b`
- Content digest: `88c4bebdc8710e6abdcfe1aaf9252e5b82df610e609f81e2eaeeab7887b34bb7`
- Candidate tree: `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G3_uniform_init_frozen_proj_rq`

## Falsifiable prediction / metrics
- If initialization/projection co-adaptation was the bottleneck, G3 should preserve G_uniform structure at init and improve or match G_uniform downstream R@10 (primary) / R@5 / NDCG@5 / NDCG@10.
- If G3 remains below G_uniform, attention-only learning or continuous supervision-to-SID alignment is the bottleneck rather than projection initialization.
- Initialization gate: `uniform_reference_exact_equal=true`, `adaptive_init_exact_equal=true`, `projection_weights_unchanged=true`.
- Downstream: Stage2 SID metrics (Section-63), Stage4 T5 R@5/R@10/NDCG@5/NDCG@10 with per-sample comparisons vs frozen G_uniform, plus structure/fusion diagnostics.
