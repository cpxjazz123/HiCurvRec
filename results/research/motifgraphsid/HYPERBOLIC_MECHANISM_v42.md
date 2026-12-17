# MotifGraphSID v42 Equal Dual-Consensus Reverse Consensus Dual-Geometry Target

## Base
- Four-node motif views (P4, K1,3, C4) from prefix graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; export fused unit directions as fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), 24,734 held-out events (38 dropped), candidate table weight decay 0.1; exact v38/v41 dual-geometry ranking objective kept unchanged: unit-temperature sum of
  1. v3-exact full-catalog 9913 Euclidean CE (`fused_anchor @ candidate_table.T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded, curvature `c=1.0`, Lorentz hyperboloid / origin tangent mapping).
- `ViewFusion.forward_with_views(..., return_attention=True)` exposes masked per-item attention `a_i` (`sum_v a_i^(v)=1` over valid views, `0` on invalid views and for no-view items); default `return_attention=False` returns the original three-tuple.
- v38 uniform probability-mean teacher gave best NDCG/SID compactness; v41 attention-weighted probability-mean teacher gave new best Stage3 R@5/R@10 and higher L1 first-hit coverage but slightly lower NDCG@5/10 and higher L3 collision. v39 hyperbolic reverse consensus and v40 logit-mean teacher were inferior.

## Mechanism Change (one hypothesis)
- Define the **equal dual-consensus teacher** as the symmetric fixed 0.5/0.5 mixture of the detached uniform probability-mean teacher (v38) and the detached attention-weighted probability-mean teacher (v41), both computed over the three single-view full-catalog Euclidean softmax distributions:
  $$p_i^{\text{uniform}} = \frac{1}{V}\sum_{v=1}^{V} \operatorname{softmax}\!\left(\operatorname{detach}(z_i^{(v)})\operatorname{detach}(W_c)^\top\right),$$
  $$p_i^{\text{attn}} = \sum_{v=1}^{V} \operatorname{detach}(\tilde a_i^{(v)})\, \operatorname{softmax}\!\left(\operatorname{detach}(z_i^{(v)})\operatorname{detach}(W_c)^\top\right), \qquad
  \tilde a_i^{(v)}=\frac{\operatorname{detach}(a_i^{(v)})}{\sum_{u}\operatorname{detach}(a_i^{(u)}) + \varepsilon},$$
  $$p_i = \frac{1}{2}p_i^{\text{uniform}} + \frac{1}{2}p_i^{\text{attn}}, \qquad
  q_i = \operatorname{softmax}\!\left(z_i^{\text{fused}} W_c^\top\right),$$
  $$L_{\text{dual-consensus}} = \frac{1}{|A|}\sum_{i\in A}\operatorname{KL}(p_i\|q_i)
  = \frac{1}{|A|}\sum_{i\in A}\sum_{j=1}^{C}p_{ij}\left(\log p_{ij} - \log q_{ij}\right).$$
  Here $V=3$, $C=9913$, $W_c$ is the detached candidate table probe, $z_i^{(v)}$ the detached unit single-view direction, and $A$ the batch anchor rows. The symmetric weight is fixed at `DUAL_CONSENSUS_ATTENTION_WEIGHT = 0.5` (equal treatment of the two consensus distributions, not tuned); teacher probabilities are detached and `log(p_ij)` uses a `1e-12` clamp only for numerical safety.
- Total loss unchanged in form and weight: `CE_euclid + CE_prototype + 1.0 * L_dual_consensus`; no new tunable hyperparameter. Export fused unit directions.

## Forward / Backward and Stop-Gradient Boundary
- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes projections, masked softmax scores (invalid score `NO_VIEW_LOGIT=-1e9`, valid-row renormalization with `clamp_min(1e-12)`), per-item normalized attention, unit fused direction `z_fused`, unit per-view directions `z_view`.
- Backward: only `q_i` in the KL term is attached to the graph; gradients reach fused anchor rows and through them anchor-row projections/attention used to produce `z_fused`; non-anchor fused rows receive zero gradient. Single-view directions, candidate table, and teacher attention weights are computed inside `torch.no_grad()` / detached, so they receive zero/no gradient from `L_dual_consensus`. Euclidean/prototype ranking losses remain attached to fused anchors and the candidate table exactly as in v38/v41.
- Conservation/boundaries: `p_i^uniform` and `p_i^attn` are valid probability distributions (nonnegative, sum to 1), hence `p_i` is a convex combination with unit sum and nonnegative entries; KL is nonnegative. Masked invalid views have zero attention; anchor items are filtered to `has_any=True`. Unit-norm fused target and the fixed two-stage boundary (learned tangent vectors supervise frozen linear RQ-VAE readout via Huber loss) are unchanged.

## Verification
- TDD new test written before implementation: exact equal-mixture formula `0.5*p_uniform + 0.5*p_attn`, differs from both attention-only and uniform-only teachers; detachment of view directions, attention weights, candidate table, and gradient only on fused anchor rows; training loss decreases and stats report `reverse_consensus_consistency_teacher_aggregation="dual_consensus_equal_mix"`, `dual_consensus_attention_weight=0.5`, `dual_consensus_reverse_consensus_consistency_dual_geometry=True`, weight `1.0`, space `full_catalog_euclidean_logits`, unit norm.
- One formal Stage2/Stage3 run, no seed rerun or ablation; compare against v3 baseline and previous best v38 via Stage4 diagnostics.

## Frozen Target
- Target sha256 `e96b1f8503e624991f6ce00a56df7788887b5abd447e5d3eb3c7b80825d01f68`, digest `5d11fce1aca5ab963b19e24ba929cf7b2cd89e256aa0061f7211c15c8610dbd9`; teacher train top10 `0.2492`, outer validation top10 `0.095845`; target unit rank `25.35`, mean pairwise cos `0.0361`, norms in `[1-1.8e-7, 1+1.2e-7]`.
