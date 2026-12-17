# MotifGraphSID v45 Dense Dual-Row Reverse Consensus Dual-Geometry Target

## Base
- Four-node motif views (P4, K1,3, C4) from prefix graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions as fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), 24,734 held-out events (38 dropped), candidate table weight decay 0.1; exact v41 dual-geometry objective kept:
  1. v3-exact full-catalog 9913 Euclidean CE (`fused_anchor @ candidate_table.T`, no self mask);
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded, curvature `c=1.0`, Lorentz hyperboloid origin tangent mapping);
  3. attention-weighted probability-mean Euclidean reverse consensus KL (v41 teacher) on batch anchor rows.
- `ViewFusion.forward_with_views(..., return_attention=True)` returns `(fused, has_any, view_directions, attention)`; attention rows are masked per-item normalized over valid views (`sum=1` for has_any, `0` otherwise).

## Mechanism Change (one hypothesis)
- v41 applies attention-weighted reverse-consensus KL only to the **batch anchor rows** (`history[-1]` item ids). Every training event also provides a **target next-item id** whose motif views/attention exist; it is used in the main CE and prototype CE as labels/catalog positions but receives no reverse-consensus consistency directly unless it appears as an anchor in another row.
- Define the per-row reverse-consensus KL for any selected item-row set \(S\):
  \[
  p_i=\sum_{v=1}^{V}\tilde a_i^{(v)}\operatorname{softmax}\!\left(\operatorname{detach}(z_i^{(v)})\operatorname{detach}(W_c)^\top\right),\qquad
  q_i=\operatorname{softmax}\!\left(z_i^{\text{fused}}W_c^\top\right),
  \]
  \[
  L_{\text{attn-rev}}(S)=\frac{1}{|S|}\sum_{i\in S}\operatorname{KL}(p_i\|q_i).
  \]
- **Dense dual-row reverse consensus** averages equally over anchor rows \(A\) and target item rows \(T\) from the same training-event batch:
  \[
  L_{\text{dual-row}}=\frac{1}{2}L_{\text{attn-rev}}(A)+\frac{1}{2}L_{\text{attn-rev}}(T).
  \]
  Target item ids are the raw next-item ids of the same training events; existing event filtering (`keep`) ensures both anchor and target items have valid fusion views and belong to full/prototype catalogs. Ties/duplicates are preserved as event-level rows. No validation/test labels are used; only training-event item ids and their motif views/attention. No new tunable hyperparameter: the two row sets are equal-weighted 0.5/0.5 by symmetry and total consistency weight remains `REVERSE_CONSENSUS_CONSISTENCY_WEIGHT = 1.0`.
- Total loss unchanged in form and weight: `CE_euclid + CE_prototype + 1.0 * L_dual-row`; export fused unit directions.

## Forward / Backward and Stop-Gradient Boundary
- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes projections, masked attention, unit fused directions, per-view unit directions. For each batch, the same detached teacher construction (detached view directions, detached normalized attention, detached candidate table) produces distributions on anchor item ids and target item ids; the student fused-view softmax is evaluated on those same item rows.
- Backward: only student `q_i` terms are attached to the graph, so gradients flow to fused rows in \(A \cup T\) for the reverse-consensus term and to anchor rows for the main Euclidean/prototype CE; rows outside \(A \cup T\) receive zero reverse-consensus gradient. Single-view directions, candidate table, and teacher attention weights are computed in `torch.no_grad()` / detached, receiving no direct gradient from the KL. Main Euclidean CE, stop-gradient Lorentz prototype CE, and the fixed exported unit fused readout target are unchanged from v41.
- Conservation/boundaries: each teacher distribution is a convex combination of valid softmax distributions (nonnegative, sums to 1); KL is nonnegative; equal row-set average keeps total consistency scale unchanged; invalid/no-view items remain excluded by event filtering and valid prototype catalog; curvature remains `c=1.0`; unit fused norm and two-stage RQ-VAE readout boundary are unchanged.

## Verification
- TDD new test written before implementation: exact `0.5 * (L_anchor_rows + L_target_rows)` dense dual-row value vs helper values, differs from anchor-only consistency; backward gives nonzero fused gradients on the union of anchor/target rows and zero elsewhere, while view directions/attention/candidate table remain detached (no gradient).
- Training test checks loss decreases and stats report `reverse_consensus_consistency_row_sets="anchors_and_targets"`, `dense_dual_row_reverse_consensus=True`, `dense_dual_row_reverse_consensus_consistency_dual_geometry=True`, `reverse_consensus_consistency_teacher_aggregation="attention_weighted_probability_mean"`, `attention_weighted_reverse_consensus_consistency_dual_geometry=True`, weight `1.0`, space `full_catalog_euclidean_logits`, unit norm.
- One formal Stage2/Stage3 run, no seed rerun or ablation; compare against v3 baseline and previous best v41 (and record v38 NDCG reference) via Stage4 diagnostics.

## Frozen Target
- Target sha256 `71cc1abdf020e322fbcec81b26a54be25dfa49f4411665a2bcfc7c7e34cc5822`, digest `a180bca7bec0f0ff12e222ff6edd0022934741c111cf7ae689eff0edbc9d0af4`; teacher train top10 `0.2416`, outer validation top10 `0.096775`; target unit rank `24.61`, mean pairwise cos `0.0363`, norms in `[1-1.8e-7, 1+1.2e-7]`.
