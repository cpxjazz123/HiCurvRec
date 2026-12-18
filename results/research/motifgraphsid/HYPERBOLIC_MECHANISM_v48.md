# MotifGraphSID v48 Symmetric Attention-Entropy Radial Hyperbolic Prototypes

## Motivation (v46 diagnostics + v47 result)

- v46 showed all exported v3/v38/v41/v43/v44/v45 targets lie on an exact unit tangent shell, so
  c=1 Lorentz distances are order-equivalent to Euclidean angular rankings; the hyperbolic branch
  had no radial hierarchy.
- v47 added deterministic attention-entropy radii `r_i = 2 - H_norm(a_i) in [1,2]` only to the
  detached prototype catalog while keeping anchors on the unit shell. This raised builder validation
  top10 to 1498 (v41 1485; Stage4 +0.053pp, p=0.0789) and slightly lowered Stage2 L3 collision
  (0.033159 vs v41 0.033461), but Stage3 fell below v3/v41/v38 all four (R@10 0.100840 vs v41
  0.106168, -0.533pp). Asymmetric radialization imposes a global radius penalty on radial
  prototypes relative to unit anchors and perturbs fused directions without a symmetric metric.
- v48 tests the symmetric form: apply the same deterministic entropy-derived radius to fused
  anchors and detached prototypes so the hyperbolic prototype branch has genuine radial-angular
  geometry on both sides, while keeping the exported unit directional target, Euclidean CE,
  reverse-consensus teacher, and all hyperparameters as v41.

## Base (exact v41 objective)

- Four motif views (P4, K1,3, C4) -> truncated SVD VIEW_DIM=32 -> masked per-item attention
  `ViewFusion` producing unit fused direction `u_i`.
- Objective:
  1. v3-exact full-catalog 9913 Euclidean CE (`u_anchor @ candidate_table.T`, no self mask);
  2. valid-catalog 9885 stop-gradient Lorentz prototype CE (self excluded, c=1);
  3. unit-weight attention-weighted probability-mean Euclidean reverse-consensus KL on anchors.
- Exported target remains v41 unit fused directions `u_i` (norm 1), no readout scale change.

## Mechanism Change: symmetric entropy-radial hyperbolic prototypes

1. Masked per-item attention `a_i` (normalized over valid views) and valid-view count `m_i`
   define normalized entropy:
   \[
   H_i^{\mathrm{norm}}=
   \begin{cases}
   0,&m_i\le 1\\
   \dfrac{-\sum_{v:m_{iv}=1}a_i^{(v)}\log a_i^{(v)}}{\log m_i},&m_i\ge 2
   \end{cases}
   \in[0,1],\qquad r_i=2-H_i^{\mathrm{norm}}\in[1,2].
   \]
2. Symmetric radial tangent points:
   \[
   \tilde p_i^{\mathrm{anchor}}=r_i\,u_i\quad (r_i\text{ detached, }u_i\text{ carries gradient}),
   \qquad
   \tilde p_j^{\mathrm{proto}}=r_j\,\operatorname{detach}(u_j)
   \quad(r_j,u_j\text{ detached}).
   \]
3. Hyperbolic prototype logits (c=1 stable tangent-chart Lorentz distance):
   \[
   s_{i,j}=-d_{\mathbb H,c=1}\!\big(\exp_0(r_i u_i),\exp_0(r_j\operatorname{detach}(u_j))\big),
   \qquad s_{i,\text{self}}=-10^9.
   \]
4. Total loss unchanged: `CE_euclid + CE_prototype + 1.0 * L_attn_rev`; exported target remains unit
   `u_i`.

## Forward / Backward / Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` returns fused units,
  view units, and masked attention; radii/r_i are deterministic from detached attention and
  valid-view counts; anchor radial tangent `r_i u_i` is used only in the prototype CE.
- Backward: only fused anchor rows receive prototype CE gradient, scaled by detached `r_i`
  through `r_i * u_i`; prototypes (`r_j u_j`) are fully detached; attention weights, view
  directions, and candidate table receive no gradient from prototype CE. Euclidean CE and
  reverse-consensus KL paths match v41.
- Conservation/constraints: `H_norm in [0,1]`, `r_i in [1,2]`, finite stable Lorentz distance,
  self-masked logits, curvature fixed 1.0, no new trainable parameters or tunable constants.

## Verification (TDD)

- Failing test before implementation: symmetric logits equal
  `-hyperbolic_distance_tangent_matrix(r_anchor*u_anchor, r_proto*u_proto_detached)` with self
  mask, differ from v47 asymmetric unit-anchor logits, raw attention receives no gradient,
  fused anchor rows receive nonzero gradient, non-anchor rows zero.
- Training tests check loss decrease and stats:
  `entropy_radial_prototypes=True`, `symmetric_entropy_radial_prototypes=True`,
  `prototype_radius_source="normalized_attention_entropy"`,
  `prototype_radius_application="anchors_and_prototypes"`, `prototype_radius_range=[1,2]`,
  unit exported fused norm.
- One formal Stage2/Stage3 run only; no seed rerun or ablation; compare v3/v41/v38 via Stage4.

## Frozen Target
- Target sha256 `607e75e2a30f45716f054a557c16ec50d32be0284bfd635c613dba3affb76e5f`,
  digest `a8b3251290529e67f0d3fd5ff9a9a5e7a8149e865c1d4eae53c45e2bd5238e32`;
  teacher training top10 `0.2357`, outer validation top10 `0.09609`; target unit rank `23.99`,
  mean pairwise cos `0.0386`, norms in `[1 - 1.2e-7, 1 + 1.2e-7]`.
- Full v48 suite and target build completed deterministically; no new trainable/tunable parameters.
