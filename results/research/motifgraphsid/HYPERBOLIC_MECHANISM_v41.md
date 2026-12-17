# MotifGraphSID v41 Attention-Weighted Reverse Consensus Dual-Geometry Target

## Base
- Four-node motif views (P4, K1,3, C4) from prefix graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), 24,734 held-out events (38 dropped), candidate table weight decay 0.1; exact v38 dual-geometry ranking objective unchanged: unit-temperature sum of
  1. v3-exact full-catalog 9913 Euclidean CE (`fused_anchor @ candidate_table.T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).
- v38 reverse consensus teacher is the detached uniform probability-space mean of the three single-view softmax distributions in full-catalog Euclidean logit space; v39 added hyperbolic reverse consensus and regressed; v40 used logit-mean teacher and stayed below v38.

## Mechanism Change (one hypothesis)
- Expose the masked per-item attention vector already computed inside `ViewFusion.forward_with_views` as `forward_with_views(..., return_attention=True)` -> `(fused, has_any, view_directions, attention)` with default `return_attention=False` preserving the existing three-tuple API.
- For every anchor item $i$, attention $a_i \in \Delta^{V-1}$ satisfies $a_i^{(v)} \ge 0$, $\sum_v a_i^{(v)} = 1$ over valid views, and $a_i^{(v)}=0$ for unavailable views; for an item with no valid view $a_i=0$. Anchor items are already filtered to `item_valid=True`, so each consistency row sums to 1.
- **Attention-weighted reverse consensus in full-catalog Euclidean logit space**:
  $$p_i = \sum_{v=1}^{V} \operatorname{detach}(a_i^{(v)})\, \operatorname{softmax}\!\left(\operatorname{detach}(z_i^{(v)})\operatorname{detach}(W_c)^\top\right), \qquad
  q_i = \operatorname{softmax}\!\left(z_i^{\text{fused}} W_c^\top\right),$$
  $$L_{\text{attn-rev}} = \frac{1}{|A|}\sum_{i \in A} \operatorname{KL}\!\left(p_i \,\|\, q_i\right)
  = \frac{1}{|A|}\sum_{i \in A}\sum_{j=1}^{C} p_{ij}\left(\log p_{ij} - \log q_{ij}\right).$$
  Here $W_c$ is the detached candidate table probe, $z_i^{(v)}$ the detached unit single-view direction, $V=3$, $C=9913$, and $A$ the batch anchor rows. Teacher probabilities are detached; use a `1e-12` clamp only inside `log(p_ij)` for numerical safety.
- Total loss unchanged in form and weight: `CE_euclid + CE_prototype + 1.0 * L_attn-rev`; no new tunable hyperparameter. Attention weights are detached in the consistency term, so the teacher aggregation follows the learned fused attention without adding a separate attention-fitting gradient. At fixed student geometry, uniform teacher is recovered when $a_i$ is uniform over all views; one-hot attention recovers the selected single view distribution.

## Forward / Backward and Stop-Gradient Boundary
- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes projections, masked softmax scores (invalid view score `NO_VIEW_LOGIT=-1e9`, rows renormalized by valid-sum with `clamp_min(1e-12)`), per-item attention `a_i`, unit fused direction `q`-input `z_fused`, and per-view unit directions `z_view`.
- Backward: only `q_i` in the KL term is attached to the graph, so gradients reach fused anchor rows and through them the anchor-row projections and attention used to build `z_fused`; non-anchor fused rows have zero gradient. Single-view directions, candidate table, and teacher attention weights are computed inside `torch.no_grad()` / detached, so they receive zero/no gradient from `L_attn-rev`. The main Euclidean/prototype ranking losses remain attached to fused anchors and the candidate table exactly as in v38.
- Conservation/boundaries: teacher $p_i$ is a convex combination of valid softmax distributions -> nonnegative and sums to 1; KL is nonnegative and zero iff student matches the attention-weighted teacher; all attention rows have finite entries (masked invalid scores `-1e9`, stable softmax); unit-norm fused target and fixed 2-stage boundary (learned tangent vectors supervise frozen linear RQ-VAE readout via Huber loss) are unchanged.

## Verification
- TDD new tests written before implementation: (a) masked attention contract in `forward_with_views(return_attention=True)` including an item with no views and an item with one view; (b) exact attention-weighted teacher formula vs old uniform mean, detachment of views/attention/candidate table and gradient only on fused anchor rows; (c) training loss decreases and stats report `attention_weighted_reverse_consensus_consistency_dual_geometry=True`, `reverse_consensus_consistency_teacher_aggregation="attention_weighted_probability_mean"`, weight `1.0`, space `full_catalog_euclidean_logits`, unit norm.
- One formal Stage2/Stage3 run, no seed rerun or ablation; compare against v3 baseline and previous best v38 via Stage4 diagnostics.

## Frozen Target
- Target sha256 `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`; teacher train top10 `0.2408`, outer validation top10 `0.09605`; target unit rank `24.60`, mean pairwise cos `0.0367`, norms in `[1-1.8e-7, 1+1.2e-7]`.
