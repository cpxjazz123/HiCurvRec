# MotifGraphSID v50 Hyperbolic Tangent-Chart RQ-VAE Structure Distillation

## Motivation (v49 SID-reference hierarchy diagnostics)

- v49 showed every evaluated SID hierarchy has multi-scale reference enrichment and nested lifts > 1,
  but v41's best Stage3 R@10 is not explained by maximal reference enrichment: v47/v48 have higher
  L1/L2/L3 enrichment yet lower Stage3, and L3 sibling mode separation is strongly negatively
  associated with Stage3 NDCG@10 (Spearman rho = -0.943, observational n=6) while L1→L2 nested
  lift@100 is positively associated (rho = +0.829 for NDCG@10, +0.657 for R@10).
- Earlier target-builder radial prototype variants (v30/v32/v47/v48) repeatedly failed; the diagnostic
  shifts the next single-axis hypothesis to the **RQ-VAE readout supervision stage**, which has so far
  always used Euclidean Huber coordinate loss on the fixed tangent target.
- The paper requires mapping learned hyperbolic coordinates through the origin tangent map to a
  fixed tangent vector and supervising the RQ-VAE cumulative quantized linear readout. v50 makes that
  supervision itself hyperbolic Lorentz tangent-chart geometry, while keeping the frozen v41 target
  and target-builder objective byte-identical.

## Base and frozen target

- MotifGraphSID v41 tree mechanism: v3-exact full-catalog 9913 Euclidean CE + valid-catalog 9885
  stop-gradient unit-fused Lorentz prototype CE + unit-weight attention-weighted probability-mean
  Euclidean reverse consensus; exported fixed tangent target is v41 unit fused directions.
- v50 reuses the exact frozen v41 target file content (target sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`,
  norm mean 1.0, effective rank 24.60) as a copied byte-identical v50 target;
  no target-builder change, no readout scale/denormalization change, no teacher change.
- RQ-VAE training recipe stays frozen: 4 cards, BATCH_SIZE_PER_RANK=4096, global batch 16384,
  1000 epochs, seed 42, STRUCTURE_ENABLED=True, STRUCTURE_WEIGHT=0.05, curvature c=1.

## Mechanism change: hyperbolic tangent-chart readout distillation

- Current v41 structure loss is mean Huber coordinate loss on valid rows:
  \[
  \mathcal{L}_{\text{Huber}}(p,t)=\operatorname{mean}_{i:\,\text{valid}}\;
  \operatorname{Huber}_\delta(\operatorname{head}(q_i)-t_i),
  \quad q_i=\sum_{l=1}^{3} q_i^{(l)},\quad \delta=1.0,\quad w=0.05.
  \]
- v50 keeps the linear readout `head` and cumulative quantized vector `q_i`, maps both predicted
  tangent `p_i = head(q_i)` and fixed target tangent `t_i` through the origin exponential map
  `exp_0` to the c=1 Lorentz hyperboloid, and computes the stable tangent-chart distance elementwise:
  \[
  s_{i}= \sinh^2\!\left(\frac{\|p_i\|-\|t_i\|}{2}\right)
  +\frac{1}{2}\sinh\|p_i\|\sinh\|t_i\|\left(1-\cos(p_i,t_i)\right)+\varepsilon^2,
  \]
  \[
  d_{\mathbb H,c=1}(p_i,t_i)=2\,\operatorname{asinh}\!\sqrt{s_i},\qquad \varepsilon=10^{-6},
  \]
  \[
  \mathcal{L}_{\text{hyp-readout}} = w\cdot
  \frac{1}{|\mathcal V|}\sum_{i\in\mathcal V} d_{\mathbb H,c=1}(p_i,t_i),
  \qquad w=\text{STRUCTURE\_WEIGHT}=0.05.
  \]
  This is the diagonal (paired-row) form of the existing stable c=1 tangent-chart Lorentz distance;
  no dense B×B matrix is materialized.
- The new function is `hyperbolic_structure_distillation_loss(head, quantized, target, valid, *,
  weight=1.0, eps=1e-6)` and replaces the Huber structure loss calls at RQ-VAE training and audit/
  audit-swap computations. `delta`/Huber constants remain in config for contract compatibility but
  are not used by the new loss; no config or schema overrides.
- Forward/backward/stop-gradient boundary:
  - target tangent `t_i` is a frozen tensor (`HyperbolicTarget`), never receives gradient;
  - gradient flows through predicted readout `head(q_i)` and cumulative quantized embeddings `q_i`
    to the RQ-VAE encoder/quantizer exactly as the previous structure loss;
  - invalid target rows are masked; zero-weight returns a zero scalar connected to the graph;
  - the main reconstruction/quantization loss and codebook/Sinkhorn assignments are unchanged.
- Conservation/numeric boundaries: `d_H >= 0`; finite for any finite tangent norms via `sinh`/`asinh`
  and `eps=1e-6`; `||t_i||=1` on valid rows; curvature fixed 1.0; no new trainable parameters and no
  new tunable constants (only fixed `eps=1e-6` matching existing tangent distance implementation).

## Verification plan (TDD)

- New failing test before implementation: `hyperbolic_distance_tangent_pairs`/loss matches the diagonal
  of `hyperbolic_distance_tangent_matrix` on random tangent pairs, is finite at zero vectors/norm
  mismatch, yields zero and graph-connected scalar for weight 0; backward reaches readout parameters
  and quantized tensor for valid rows, target tangent gets no gradient, invalid rows masked.
- Trainer wiring test: mechanism identity updated; `test_trainer_wiring` confirms frozen constants,
  target load (copied v41 target with exact hashes), and uses the hyperbolic loss function symbol in
  training/audit paths.
- One formal Stage2/Stage3 run only (same target content, only structure loss mechanism differs);
  compare against v3/v41/v38 with stage4 diagnostics; no seed rerun or ablation.

## Frozen Target and Verification
- v50 target file `results/research/motifgraphsid/motifgraphsid_target_v50_hyperbolic.npz` is a
  byte-identical copy of the v41 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`.
- TDD: hyperbolic pair distance matches diagonal of
  `hyperbolic_distance_tangent_matrix` (including zero-norm finiteness), hyperbolic structure loss
  matches c=1 tangent-chart formula, differs from Huber, reaches readout and encoder with target
  detached, masks invalid rows and returns zero for weight 0/empty mask. Full v50 suite: 55 passed.
