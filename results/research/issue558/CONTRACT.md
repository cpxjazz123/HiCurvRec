# Issue #558 contract — IsoGeoAlignRQ

## Mode and boundary
`FROZEN`: only the candidate mechanism, its dedicated tests, and this evidence directory
change. The #501 `graphwedge` baseline, public Stage2/Stage3/Stage4 infra, and `assets/`
remain read-only.

## Mechanism
Start from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`; keep `model/`,
`graphcoord.py`, and `graphwedge.py` byte-identical. Add `curvdiff.py` with the same
product-geodesic geometry as #550/#555 and one new operation:

For valid rows, compute the differentiable per-block RMS of the readout prediction

$$\hat{s}_k=\sqrt{\operatorname{mean}_{i\in V}\frac{\|\hat y_i^{(k)}\|_2^2}{8}+10^{-12}},$$

project it to the target block shell

$$\hat y_{\mathrm{iso}}^{(k)}=\hat y^{(k)}\frac{s_k^*}{\hat s_k},$$

and minimize

$$\mathcal L_{\mathrm{isogeo}}=\mathrm{weight}\cdot\mathbb E_{i\in V}
\left[\mathrm{Huber}_{\delta=1}\left(\frac{D_{\mathbf c^*}(\hat y_{\mathrm{iso},i},y_i^*;\mathbf s^*)}{\sqrt{32}}\right)\right].$$

Encoder, RQ layers, L1/L2 Euclidean argmin, L3 Sinkhorn, decoder, STE, KMeans seed and the
rigid linear readout stay unchanged. The projection is exactly invariant to a positive
rescaling of `head(q)`; it removes the radial degree of freedom that #555 used to inflate
the representation.

## Root cause and causal path
#555's unconstrained geodesic Huber has a radial gradient through `head(q)`. The negative
curvature block's `atanh` geometry makes radial growth cheap, so the latent norm and
effective rank grow (`quant_error 0.106375`, `effective_rank 10.4785`). The 256-word L2
codebook cannot track the high-rank residual; L2 first failures rise from 7,965 to 8,939
(+974), overwhelming the L1/L3/4th-code gains. The radial projection removes exactly
this channel; the remaining gradient is angular/local topology alignment.

## Falsifiable prediction
- H20: Stage3 hits **>= 2,481** (gate A, +30 vs graphwedge 2,451), with `quant_error`
  returning toward ~0.060, `effective_rank` toward ~4.1, and L2 first failures <= 7,965.
- H21: if the run is still < 2,481 with healthy quantisation, the residual L2 loss is a
  hard-code assignment problem, not a readout-metric problem. Either outcome is a valid
  single formal result; no seed or ablation runs.

## Decision metrics
Primary: Stage3 hits/Recall@10 on the same 24,772 rows vs graphwedge
`0.09894235427095108` / 2,451. Secondary: L1/L2/L3/4th first failures, conditional
L2|L1 and L3|L2, zero-hit shares, `er`; Stage2 SID `differing_items == 0`, collision,
occupancy, `quant_error`, `effective_rank`, `l1_hard_er`, `audit_loss`,
`audit_swap_delta`, `head_max_rank_diff == 0`, and target `c*/s*` plus held-out raw and
isotropic distortion.

## Inputs/output
- Baseline: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` (frozen).
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphwedge_isogeoalign_rq`.
- Target: `results/research/issue558/motif_wedge_isogeoalign_coords.npz`
  sha256 `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57`,
  digest `95267f568521dc31456b6741ab4788efd785c861fb5737a345b81f92bfb03868`,
  coverage `0.9990929248135456`, plus `target_identity.json`.
- Stage2/3/4 and R2 follow the frozen protocol; no retraining of the baseline.
