# Issue #562 contract — CurvQuantRQ

## Mode and boundary
`FROZEN`: only the candidate quantizer, its dedicated tests and this evidence directory
change. `#501 graphwedge`, public Stage2/Stage3/Stage4 infra, and `assets/` are read-only.

## Mechanism
Start from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`; keep `graphcoord.py` and
`graphwedge.py` byte-identical. In the candidate quantizer, split the 32-d latent into
four 8-d blocks and learn four signed block curvatures
`c_k = 0.8 tanh(alpha_k)`, with `alpha_k(0)=0`.

At each RQ level, with current block RMS scales `s_k`, select the codeword by the exact
product-geodesic distance

$$d_c^2(r,e_j)=\sum_{k=1}^{4}s_k^2\,d_{c_k}^2\!\left(\exp_0^{c_k}(r^{(k)}/s_k),
\exp_0^{c_k}(e_j^{(k)}/s_k)\right),$$

and update the residual by

$$r_{\ell+1}^{(k)}=s_k\log_0^{c_k}\!\left((-\exp_0^{c_k}(e_{j^*}^{(k)}/s_k))
\oplus_{c_k}\exp_0^{c_k}(r_\ell^{(k)}/s_k)\right).$$

The commitment/codebook loss uses the same geodesic squared distance. The external graph
readout is the frozen #501 Euclidean `WedgeTarget` + `graph_coordinate_loss`; no `beh`
pairs, no full-graph co-occurrence target. At `alpha=0` the quantizer is numerically the
#501 Euclidean quantizer.

## Root cause and causal path
#555/#558/#560 applied curvature only to the external readout. Euclidean codeword
selection and `r-e` subtraction remained inside the quantizer, so the L2 partition could
not follow the curved mid-scale geometry. Moving distance and residual recursion into the
quantizer makes the L2 assignment itself curvature-aware while leaving the #501 target
and readout unchanged.

## Falsifiable prediction
H26: Stage3 hits **>= 2,481** (gate A, +30 vs graphwedge 2,451), with L2 first failures
<= 7,965. H27: if L2 remains above 7,965 with nonzero curvature evolution, the limit is
codebook capacity/parameterization rather than missing quantizer curvature.

## Decision metrics
Primary: hits/Recall@10 on 24,772 rows vs graphwedge `0.09894235427095108` / 2,451.
Secondary: L1/L2/L3/4th first failures, L2|L1/L3|L2, zero-hit shares, `er`; Stage2 SID
`differing_items == 0`, collision, occupancy, `quant_error`, `effective_rank`,
`l1_hard_er`, final `alpha`/curvatures and `alpha_max_rank_diff == 0`; Stage4 PASS.

## Inputs/output
- Baseline: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphwedge_curvquant_rq`.
- Target: frozen `#501` wedge target (`results/research/issue501/motif_wedge_coords.npz`);
  no new target file or sidecar.
- Stage2/3/4 and R2 follow the frozen protocol; baseline is never retrained.
