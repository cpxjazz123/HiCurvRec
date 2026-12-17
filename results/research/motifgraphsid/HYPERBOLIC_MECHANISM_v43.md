# MotifGraphSID v43 Attention-Weighted Logit-Consensus Dual-Geometry Target

## Base
- Four-node motif views (P4, K1,3, C4) from prefix graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions as fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), 24,734 held-out events (38 dropped), candidate table weight decay 0.1; exact v41 dual-geometry ranking objective unchanged: unit-temperature sum of
  1. v3-exact full-catalog 9913 Euclidean CE (`fused_anchor @ candidate_table.T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded, curvature `c=1.0`, Lorentz hyperboloid / origin tangent mapping).
- `ViewFusion.forward_with_views(..., return_attention=True)` exposes masked per-item attention `a_i` (`sum_v a_i^(v)=1` over valid views, `0` on invalid views and no-view items); default `return_attention=False` returns the original three-tuple.
- Previous evidence: v38 uniform probability-mean reverse teacher gives best NDCG/SID compactness; v40 uniform logit-mean teacher is slightly below v38; v41 attention-weighted probability-mean teacher gives current best Stage3 R@5/R@10 (0.084733/0.106168) and higher L1 first-hit coverage; v42 equal uniform+attention probability mixture severely regresses Stage3 despite target rank improvement; v39 hyperbolic reverse consensus regresses.

## Mechanism Change (one hypothesis)
- Keep the exact v41 dual-geometry ranking objective and replace only the reverse-consensus teacher aggregation with an **attention-weighted logit-consensus teacher**:
  $$l_{i,j}^{(v)} = \operatorname{detach}(z_i^{(v)})\operatorname{detach}(W_c)_j^\top, \qquad
  \tilde a_i^{(v)} = \frac{\operatorname{detach}(a_i^{(v)})}{\sum_{u=1}^{V}\operatorname{detach}(a_i^{(u)}) + \varepsilon},$$
  $$m_{i,j} = \sum_{v=1}^{V}\tilde a_i^{(v)} l_{i,j}^{(v)}, \qquad
  p_i = \operatorname{softmax}\!\left(m_i\right), \qquad
  q_i = \operatorname{softmax}\!\left(z_i^{\text{fused}} W_c^\top\right),$$
  $$L_{\text{attn-logit-consensus}} = \frac{1}{|A|}\sum_{i\in A}\operatorname{KL}(p_i\|q_i)
  = \frac{1}{|A|}\sum_{i\in A}\sum_{j=1}^{C} p_{i j}\left(\log p_{i j} - \log q_{i j}\right).$$
  Here $V=3$, $C=9913$, $W_c$ is the detached candidate table probe, $z_i^{(v)}$ the detached unit single-view direction, and $A$ the batch anchor rows. Normalized attention weights are detached; teacher logits are the weighted average of detached single-view Euclidean logits, then `softmax` gives teacher distribution. No new tunable hyperparameter; temperature fixed at 1.
- Total loss unchanged in form and weight: `CE_euclid + CE_prototype + 1.0 * L_attn_logit_consensus`; export fused unit directions.

## Forward / Backward and Stop-Gradient Boundary
- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes projections, masked softmax scores (invalid score `NO_VIEW_LOGIT=-1e9`, valid-row renormalization with `clamp_min(1e-12)`), per-item normalized attention, unit fused direction `z_fused`, and per-view unit directions `z_view`.
- Backward: only `q_i` in the KL term is attached to the graph; gradients reach fused anchor rows and through them anchor-row projections/attention used to produce `z_fused`; non-anchor fused rows receive zero gradient. Single-view directions, candidate table, and teacher attention weights are computed inside `torch.no_grad()` / detached, so they receive zero/no gradient from `L_attn_logit_consensus`. Euclidean/prototype ranking losses remain attached to fused anchors and the candidate table exactly as in v38/v41.
- Conservation/boundaries: the teacher logits weighted average generates a valid softmax probability distribution (nonnegative, sum to 1); KL is nonnegative and zero iff student matches the attention-weighted logit-consensus teacher. Masked invalid views have zero attention; anchor items are filtered to `has_any=True`. Unit-norm fused target and fixed two-stage boundary (learned tangent vectors supervise frozen linear RQ-VAE readout via Huber loss) are unchanged.

## Verification
- TDD new test written before implementation: exact logit-consensus formula `teacher=softmax(sum_v normalized_attn_v * detached_view_logits_v)`, differs from attention probability-mixture and uniform logit-mean; detachment of view directions, attention weights, candidate table, and gradient only on fused anchor rows; training loss decreases and stats report `reverse_consensus_consistency_teacher_aggregation="attention_weighted_logit_mean"`, `attention_weighted_logit_consensus_consistency_dual_geometry=True`, weight `1.0`, space `full_catalog_euclidean_logits`, unit norm.
- One formal Stage2/Stage3 run, no seed rerun or ablation; compare against v3 baseline and previous best v41 (and record v38 NDCG reference) via Stage4 diagnostics.

## Frozen Target
- Target sha256 `61353ab52e59dcb8e32b1c078f45f28b6a3464f1a539d1008cb1e47b9c2c45e3`, digest `a6bf3263f499a77693b88790c8a72036471406961118fe35994d02f581d1dcf9`; teacher train top10 `0.2460`, outer validation top10 `0.096492`; target unit rank `24.88`, mean pairwise cos `0.0311`, norms in `[1-1.2e-7, 1+1.2e-7]`.
