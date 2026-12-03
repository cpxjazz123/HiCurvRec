# Issue #560 contract — HierCurvPrefixRQ

## Mode and boundary
`FROZEN`: only the candidate mechanism, its dedicated tests and this evidence directory
change. The #501 `graphwedge` baseline, public Stage2/Stage3/Stage4 infra, and `assets/`
remain read-only.

## Mechanism
Start from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`; keep `graphcoord.py` and
`graphwedge.py` byte-identical. Reuse the #558 block-RMS-locked same-manifold geodesic
readout and expose the three cumulative residual-quantization prefixes

$$s_1=q_1,\qquad s_2=q_1+q_2,\qquad s_3=q_1+q_2+q_3,$$

with the public quantized vector exactly `s_3`. Apply the shared readout head to all three
prefixes:

$$\mathcal L_{\mathrm{hier}}
= \sum_{\ell=1}^{3}\pi_\ell\,\mathcal L_{\mathrm{iso\text{-}geo}}
\bigl(\mathrm{head}(s_\ell),Y^*;c^*,s^*\bigr),\qquad
\pi=(0.15,0.35,0.50).$$

No new parameters, no inference change, no fixed curvature, no `beh` pairs, no ordinary
full-graph diffusion coordinate. The total auxiliary scale is unchanged because the
weights sum to one.

## Root cause and causal path
#550/#555/#558 supervised only the final `s3`. On the curved readout, L1 became the coarse
skeleton and L3 the fine correction, while the middle prefix `s2` had no geometric target.
L2 first failures stayed at 8,939 (#555) and 9,140 (#558) versus graphwedge 7,965. Directly
aligning `s1/s2/s3` with fixed convex weights forces the L2 codebook to partition the
mid-scale manifold neighborhood instead of inheriting an unsupervised residual.

## Falsifiable prediction
H23: Stage3 hits **>= 2,481** (gate A, +30 vs graphwedge 2,451), with L2 first failures
<= 7,965 while retaining the #558 L1/L3 gains. H24: a fault-free failure with non-degenerate
prefix gradients points to codebook/assignment capacity or geometry, not missing prefix
supervision.

## Decision metrics
Primary: hits/Recall@10 on 24,772 rows vs graphwedge `0.09894235427095108` / 2,451.
Secondary: L1/L2/L3/4th first failures, conditional L2|L1/L3|L2, zero-hit shares, `er`;
Stage2 SID `differing_items == 0`, collision, occupancy, `quant_error`, `effective_rank`,
`l1_hard_er`, per-prefix audit losses/swap deltas, `head_max_rank_diff == 0`; target
`c*/s*` and held-out geometry audit.

## Inputs/output
- Baseline: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphwedge_hiercurv_rq`.
- Target: `results/research/issue560/motif_wedge_hiercurv_coords.npz`,
  sha256 `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57`,
  digest `95267f568521dc31456b6741ab4788efd785c861fb5737a345b81f92bfb03868`,
  coverage `0.9990929248135456`, plus `target_identity.json`.
- Stage2/3/4 and R2 follow the frozen protocol; baseline is never retrained.
