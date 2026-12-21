# Round 156 contract: G8 item-shared global view attention

## Mechanism
- Uniform-initialized frozen-projection adaptation (same as G3/G7): exact bitwise G_uniform replay (`max_abs_diff=0`), projections frozen, native dynamic vocab and all immutable settings unchanged.
- Replace per-item scorer MLPs with one shared vector of 3 global view logits (`GlobalViewFusion`), initialized to zero (uniform 1/3 over fully available views), masked softmax per item according to view availability; every item uses the same view weights for its availability pattern.
- Train only the 3 shared logits with the identical G7 objective `L_global_pearson + L_local_contrastive / log(N-1)` (k=10, temperature 1.0, deterministic row top-10 positives, fixed equal weight).

## Target
- Spec: `G8`; name: `rq2_G8_global_view_attention`
- target sha256 `c052168a905690d8e0b3042578e8197c75a6848fdc9c23802ec588bb4c83fa85`
- content_digest `c5855e6cf62dca94fd46fa8b468c45d2d4b1cdfe827f3f6eab1b6b1486609884`
- Candidate tree: `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G8_global_view_attention_rq`
- Target checks: uniform reference exact equal `true`, adaptive init exact equal `true`, projection weights unchanged `true`, repeat verification bitwise identical across two processes; uniform replay final loss `0.5582905`, G8 initial loss `1.2461216`, final loss `1.2461167`; global logits C4 `+0.004721`, K1,3 `-0.003625`, P4 `-0.001565`; effective attention means C4 `0.319069`, K1,3 `0.340014`, P4 `0.340917`.

## Falsifiable prediction
G8 should preserve target geometry while reducing L1 code fragmentation (distinct L1 toward uniform 52 and conditional G3 toward 1.758), with test R@10 at least matching G7 `0.100153` and ideally closing the `-0.0969 pp` gap to G_uniform `0.101122`. If G8 does not improve, even global shared view weighting is insufficient.
