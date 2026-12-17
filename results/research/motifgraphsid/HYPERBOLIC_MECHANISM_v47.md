# MotifGraphSID v47 Deterministic Attention-Entropy Radial Hyperbolic Prototypes

## Diagnostic motivation (v46)

- All six evaluated targets (v3/v38/v41/v43/v44/v45) lie on an exact unit tangent shell (norm std
  ≈ 3.3e-8). On this shell, c=1 Lorentz hyperbolic distance and Euclidean inner-product distance
  induce identical neighbor rankings (neighbor overlap 1.0 at k=5/10/20/50/100; pairwise Spearman
  ≈ 1.0), and hyperbolic outer/inner branch ratios are slightly smaller than Euclidean chord ratios.
- Independent validation multi-scale reference agreement is low and flat across candidates
  (overlap@10 0.116–0.119, overlap@100 0.072–0.074, per-item Spearman 0.047–0.058); v41 is not
  distinguished by target rank/reference agreement, and target validation top10 does not predict
  Stage3 across the six candidates.
- Therefore the current dual-geometry prototype branch has no radial hierarchy to test the paper's
  broad-group → nested-subgroup hypothesis, while changing the exported target scale/teacher
  aggregation has repeatedly destabilized Stage3 (v4/v5/v42/v43/v44/v45).
- v47 gives the hyperbolic branch genuine radial depth using a deterministic, non-learned function
  of detached attention entropy, while leaving the exported v41 unit angular target and all ranking
  / consensus loss forms untouched.

## Base (exact v41)

- Four motif views (P4, K1,3, C4) from prefix graph diffusion, truncated SVD (`VIEW_DIM=32`),
  masked per-item attention `ViewFusion`; fused unit direction `u_i = normalize(fused_i)` exported
  as the fixed tangent-space RQ-VAE readout target.
- Full catalog 9913 (v3 exact), 24,734 held-out events (38 dropped); candidate table weight decay 0.1.
- Objective:
  1. v3-exact full-catalog 9913 Euclidean CE (`u_anchor @ candidate_table.T`, no self mask);
  2. valid-catalog 9885 stop-gradient Lorentz prototype CE (self-excluded, `c=1.0`);
  3. unit-weight attention-weighted probability-mean Euclidean reverse-consensus KL on batch
     anchors (`REVERSE_CONSENSUS_CONSISTENCY_WEIGHT = 1.0`).

## Mechanism Change (one hypothesis): deterministic radial prototypes

- `ViewFusion.forward_with_views(..., return_attention=True)` exposes masked per-item normalized
  attention `a_i ∈ Δ^{valid views}` (`sum_v a_i^(v)=1` for items with valid views; `0` otherwise)
  and fused unit direction `u_i`.
- For each valid prototype item `j` with valid-view count `m_j = #{v: mask_{jv}=true}` and
  valid-view attention weights `a_j` (masked zeros excluded in the entropy summation), define
  normalized attention entropy:
  \[
  H_j^{\text{norm}} =
  \begin{cases}
  0, & m_j \le 1,\\
  \dfrac{-\sum_{v:\,m_{jv}=1} a_{j}^{(v)} \log a_j^{(v)}}{\log m_j}, & m_j \ge 2,
  \end{cases}
  \qquad H_j^{\text{norm}} \in [0, 1].
  \]
  Multiview uniform attention gives `H_norm = 1` (broad/shared motif group); concentrated
  attention gives `H_norm → 0` (specialized motif view); single-view items get `H_norm = 0`.
- Define a deterministic radius in `[1, 2]` (no learned radial parameter and no tunable weight):
  \[
  r_j = 2 - H_j^{\text{norm}}, \qquad p_j = r_j\, \operatorname{detach}(u_j).
  \]
  Here `u_j = detach(z_j^fused)` is the unit fused tangent direction; all prototype construction
  (`a_j`, `H_j`, `r_j`, `p_j`) is computed under `torch.no_grad()` / detached.
- Hyperbolic prototype CE uses the existing stable tangent-chart Lorentz distance with `c=1.0`
  on anchor unit tangent `u_i` vs radialized prototype tangent `p_j = r_j z_j^fused`:
  \[
  s_{i,j} = -d_{\mathbb{H},c=1}\!\left(\exp_0(u_i), \exp_0(r_j \operatorname{detach}(z_j^{\text{fused}}))\right),
  \qquad s_{i,\text{self}} = -10^9,
  \]
  with `hyperbolic_distance_tangent_matrix` already supporting unequal tangent norms through its
  radial `sinh(0.5*(||u||-||v||))` term and stable `eps=1e-6` regularization.
- Total loss unchanged in form and weight: `CE_euclid + CE_prototype + 1.0 * L_attn_rev`.
  The **exported target remains v41 unit directions** (`u_i`, norm 1); no target rescaling,
  no change to Euclidean CE, reverse-consensus teacher, candidate table, attention scorer, or
  training hyperparameters.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` returns masked attention and
  units; prototype radii are computed from detached attention entropy; prototype tangent points
  `p_j = r_j * detach(u_j)` have norm in `[1,2]` (`r_j=1` for maximally broad/multiview-uniform
  attention, approaching `2` for maximally concentrated attention).
- Backward: only anchor tangent rows `u_i = fused[anchor]` carry gradients through the hyperbolic
  prototype CE; prototype catalog radii (`r_j`) and directions (`u_j` detached) receive no
  prototype-branch gradient. Main Euclidean CE, prototypical self-exclusion, attention-weighted
  reverse-consensus KL, and fused-anchor attention/projection gradients remain as v41. The exported
  unit fused target remains the only readout target for Stage2 RQ-VAE Huber structure
  distillation; no radial target-scale change is introduced.
- Conservation/boundaries: `H_norm ∈ [0,1]` by construction (entropy nonnegative, `≤ log m_j`);
  `r_j ∈ [1,2]` finite; valid prototype catalog 9885 excludes no-view items; self-match masked;
  curvature fixed `1.0`; hyperbolic distance finite via `eps=1e-6`; no new trainable parameters or
  tunable constants (constants 1 and 2 define the bounded normalized shell depth, analogous to the
  existing `REVERSE_CONSENSUS_CONSISTENCY_WEIGHT=1.0` and `NO_SELF_LOGIT` fixed constants).

## Frozen Target
- Target sha256 `940460a38973a6e2ac8277274551aee727522f766a0e6ca4fe4c9e6977c843f7`,
  digest `1c26b48f2c7b1fbd3791d78c2771822ea6531d87c14a6cb8041296671dfe3559`;
  teacher training top10 `0.2441`, outer validation top10 `0.09625`; target unit rank `24.65`,
  mean pairwise cos `0.0357`, norms in `[1 - 1.2e-7, 1 + 1.2e-7]`.

## Verification (TDD)

- New failing tests before implementation: bounded normalized attention-entropy radius (uniform
  multiview -> `r=1`; one-hot -> `r=2`; single valid view -> `r=2`; invalid/no-view -> excluded
  zero); detached prototype radius/direction construction (no gradient through attention/views);
  radialized Lorentz prototype logits equal `-hyperbolic_distance_tangent_matrix(u_anchor, r*u_prototype)`
  with self-mask `NO_SELF_LOGIT`; backward gives nonzero gradient only on fused anchor rows.
- Training tests check loss decreases and stats report `entropy_radial_prototypes=True`,
  `prototype_radius_source="normalized_attention_entropy"`, `prototype_radius_range=[1,2]`,
  unit exported fused norm, `reverse_consensus_consistency_teacher_aggregation="attention_weighted_probability_mean"`,
  `attention_weighted_reverse_consensus_consistency_dual_geometry=True`.
- Full v47 suite: **54 passed**; target builder completed deterministically with unit-norm fused
  coordinates and `entropy_radial_prototypes=True`.
- One formal Stage2/Stage3 run only, no seed rerun or ablation; compare against v3 baseline, best
  v41 (R@5/R@10), and v38 (NDCG) with Stage4 diagnostics; if v47 fails, report radial range/geometry
  statistics and revert to v41 without further teacher microvariants unless new diagnostic evidence.
