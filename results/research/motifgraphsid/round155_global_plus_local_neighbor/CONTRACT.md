# Round 155 contract: G7 global correlation plus normalized local neighbor supervision

## Mechanism
- Uniform-initialized frozen-projection attention-only adaptation (same as G3/G6): exact bitwise G_uniform replay initialization (`max_abs_diff=0`), projections frozen, all immutable settings and native dynamic vocab preserved.
- Phase 2 objective:
  `L_G7 = L_global_pearson + L_local_contrastive / log(N - 1)`
  where `L_global_pearson = 1 - Pearson corr(cos(h_i,h_j), s_ij)` over all off-diagonal train-support pairs, and `L_local_contrastive` is the listwise top-10 JSD neighbor contrastive loss (unit cosine logits, fixed temperature 1.0, deterministic row top-10 positives, all other support items as denominator, self excluded), `N=3087` train-support items. Fixed weights 1.0; no parameter tuning.

## Target
- Spec: `G7`; name: `rq2_G7_global_plus_local_neighbor`
- target sha256 `9982a29ce528f99f44d618b6337c949fb2b24438076d3f7a265c68347bbd748d`
- content_digest `c01585637bdfacee291b979bc7b3b6e932ee93a7312053cdbd2433fecf6614ec`
- Candidate tree: `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G7_global_plus_local_neighbor_rq`
- Target checks: uniform reference exact equal `true`, adaptive init exact equal `true`, projection weights unchanged `true`, two independent target processes bitwise identical; uniform replay final loss `0.5582905`, G7 initial loss `1.2457882`, final loss `1.2422111`; attention means C4 `0.327151` / K1,3 `0.320884` / P4 `0.351965`.

## Falsifiable prediction
G7 should avoid G6 target geometry collapse while keeping local neighbor alignment: target effective rank near G3 (`27.50`) and valid Pearson near G3 (`0.4159`), improved top-10 overlap over G3 (`0.0564`) and G6 (`0.0404`), and SID/T5 R@10 above G3 (`0.097974`) and approaching/exceeding G_uniform (`0.101122`).
