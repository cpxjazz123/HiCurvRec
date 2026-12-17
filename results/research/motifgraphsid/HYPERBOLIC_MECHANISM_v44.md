# MotifGraphSID v44 Attention-Weighted View-Consensus Hyperbolic Prototypes

## Base
- Four-node motif views (P4, K1,3, C4) from prefix graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions as fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), 24,734 held-out events (38 dropped), candidate table weight decay 0.1; exact v41 objective kept:
  1. v3-exact full-catalog 9913 Euclidean CE (`fused_anchor @ candidate_table.T`, no self mask);
  2. valid-catalog 9885 stop-gradient Lorentz prototype CE (self-excluded, curvature `c=1.0`);
  3. unit-weight attention-weighted probability-mean Euclidean reverse consensus KL (v41 teacher) on fused anchor rows.
- `ViewFusion.forward_with_views(..., return_attention=True)` returns `(fused, has_any, view_directions, attention)` where `view_directions[v]` is the unit normalized projection direction for motif view `v` (zero on invalid views), and `attention` is masked per-item normalized attention over valid views (`sum_v a_i^(v)=1` for items with any valid view, `0` for no-view items).

## Mechanism Change (one hypothesis)
- Replace the stop-gradient hyperbolic prototype catalog directions (currently detached fused directions `z_j^fused`) with **attention-weighted normalized view-consensus prototypes**:
  $$a_{j}^{(v)}\ge 0,\quad a_j^{(v)}=0\ \text{for invalid views},\quad \tilde a_j^{(v)}=\frac{a_j^{(v)}}{\sum_{u=1}^{V}a_j^{(u)}+\varepsilon},$$
  $$c_j=\sum_{v=1}^{V}\tilde a_j^{(v)}\,\operatorname{detach}(z_j^{(v)}),\qquad
  p_j=\frac{c_j}{\|c_j\|_2}\quad(\text{unit tangent direction, } \operatorname{detach}(p_j)).$$
  For items with no valid view, `p_j=0` (they are excluded by the valid prototype catalog 9885). All `z_j^(v)` and attention weights `a_j` are detached in this prototype construction.
- Map anchor tangent `u_i = z_i^fused` and prototype tangent `p_j` through the origin tangent chart to the Lorentz hyperboloid of curvature `c=1.0` (`exp_0`), and rank with stable negative hyperbolic distance:
  $$s_{i,j}=-d_{\mathbb{H}^1}(u_i,p_j),\qquad
  d_{\mathbb{H}^1}(u,v)=\frac{2}{\sqrt{c}}\operatorname{asinh}\!\sqrt{\sinh^2\!\left(\frac{\|u\|-\|v\|}{2}\right)+\frac{1}{2}\sinh\|u\|\sinh\|v\|\,(1-\cos\angle(u,v))+\varepsilon^2}$$
  with the implementation's `hyperbolic_distance_tangent_matrix` stable tangent formula (`eps=1e-6`), then `s_{i,j}=-1e9` for catalog self-matches (`NO_SELF_LOGIT`). No new tunable hyperparameter; curvature stays fixed `1.0`.
- Total loss unchanged in form and weight: `CE_euclid + CE_prototype + 1.0 * L_attn_rev`; there are no new weights or temperatures.

## Forward / Backward and Stop-Gradient Boundary
- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces projections, masked attention scores/renormalized attention, unit fused directions, and per-view unit directions. The prototype dictionary is computed from detached view directions and detached normalized attention; the prototype branch logits compare fused anchor directions to detached prototype directions over valid catalog 9885 with self-exclusion.
- Backward: the hyperbolic prototype CE gradient reaches only fused anchor rows through `u_i = z_i^fused`; prototype catalog rows are detached via `torch.no_grad()` and `.detach()`, so per-view projection/attention scores receive no direct prototype-branch gradient through prototype construction or catalog prototypes (they still receive gradients through the fused anchor path as in v41). The reverse-consensus KL, Euclidean CE, and prototype CE together train the fused anchor geometry; the fixed exported unit fused directions remain the only target read by Stage2 RQ-VAE linear readout.
- Conservation/boundaries: attention rows are normalized convex weights (sum 1 over valid views), so `p_j` is a valid unit tangent direction for every valid prototype; mapping through the origin tangent chart and `c=1` Lorentz distance is finite due to `eps` stabilization; self-exclusion prevents trivial self-retrieval; invalid/no-view items are excluded by the 9885 valid prototype catalog; unit-norm fused target and the fixed two-stage boundary are unchanged.

## Verification
- TDD new test written before implementation: exact attention-weighted normalized view-consensus prototype formula (including zero no-view row and unit norm), detached prototype construction (no view/attention gradient), Lorentz negative-distance logits match `hyperbolic_distance_tangent_matrix` on detached consensus prototypes with `NO_SELF_LOGIT` self mask, and backward only fused anchor rows receive nonzero gradient while prototype construction stays detached.
- Training test checks loss decreases and stats report `attention_weighted_consensus_prototypes=True`, `prototype_source="attention_weighted_view_consensus"`, `reverse_consensus_consistency_teacher_aggregation="attention_weighted_probability_mean"`, `attention_weighted_reverse_consensus_consistency_dual_geometry=True`, model constant and unit-norm fused output.
- One formal Stage2/Stage3 run, no seed rerun or ablation; compare against v3 baseline and previous best v41 (and record v38 NDCG reference) via Stage4 diagnostics.

## Frozen Target
- Target sha256 `8ca71150858ba1ffc1ac0334e8238aa1b6a943bd8cd3345d38a11de31e709d13`, digest `107824901f2c26967e12c8e129ef26888ed3ea2d297a53d33d57ef7cf56d6923`; teacher train top10 `0.2087`, outer validation top10 `0.094348`; target unit rank `21.64`, mean pairwise cos `0.0496`, norms in `[1-1.2e-7, 1+1.2e-7]`.
