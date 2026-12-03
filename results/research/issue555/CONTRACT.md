# Issue #555 contract — CurvAlignDiffRQ

## Mechanism
Copy the frozen #501 `graphwedge` tree. Keep `model/`, `graphcoord.py`, `graphwedge.py`
byte-identical. Add `curvdiff.py` from #550 (same all-autograd `sqrt(|c|)`, complete
`exp→Möbius→log`, dynamic 4-block scales) plus `GeoTarget` and `geodesic_coordinate_loss`.
Stage2 changes only the readout loss:
`L_geo = weight * mean_valid Huber_{delta=1}( D_{c*,s*}(head(q), raw) / sqrt(32) )`,
where `c*`, `s*` come from the target `.npz`; all RQ/encoder/decoder/STE/KMeans constants
are the #501 originals.

## Root cause and causal path
The target's `raw` is the manifold fit; `coords` is an isotropic Euclidean frame whose
distortion rebounds 8-11x. The readout previously regressed `coords`; now it regresses the
same raw product-geodesic geometry, so the curvature signal is not discarded at the Stage2
boundary.

## Falsifiable prediction
If H16 holds, Stage3 hits exceed graphwedge `2,451`; gate A requires `>= 2,481` (+30). If
the run is `<= 2,451`, the readout-frame rebound is not the binding constraint (H17), which
is a valid negative result.

## Decision metrics
Primary: Stage3 hits/R@10 on 24,772 rows vs graphwedge `0.09894235427095108` / `2,451`.
Secondary: L1/L2/L3/4th first failures, conditional survival, zero-hit shares, `er`; Stage2
SID `differing_items == 0`, collision, occupancy, `quant_error`, `l1_hard_er`, geodesic
`audit_loss`/`audit_swap_delta`, `head_max_rank_diff == 0`, and target `c*/s*` plus raw and
isotropic held-out distortion.

## Inputs/output
Baseline copy: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` (read-only).
Candidate: `stage2_RQ-VAE/TIGER_2018_graphwedge_curvalign_rq`.
Target: `results/research/issue555/motif_wedge_curvalign_coords.npz`
(sha256 `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57`,
digest `95267f568521dc31456b6741ab4788efd785c861fb5737a345b81f92bfb03868`,
coverage `0.9990929248135456`), plus `target_identity.json`.
Stage2/3/4 artifacts and R2 follow the frozen protocol.
