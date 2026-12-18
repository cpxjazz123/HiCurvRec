# MotifGraphSID v51 Symmetric Dual-Geometry RQ-VAE Readout Distillation

## Motivation and base

- v49 SID-reference diagnostics showed reference enrichment is not monotonic with Stage3;
  balanced coarse/L2 nesting matters more than over-fine L3 separation.
- v50 replaced the v41 Huber readout objective with pure c=1 Lorentz tangent-chart readout
  distance on exact v41 target: Stage2 L3 collision reached the best value in the study
  (`0.020460` vs v41 `0.033461`), NDCG@10 became slightly above v3 (`0.076279` vs `0.075952`),
  but Stage3 R@10/R@5 fell below v3 (`0.102656`/`0.082230`), L1 hits dropped (`13048` vs v41
  `16048`), and quant_error/effective-rank warnings appeared (`0.463`/`17.64`).
- v51 keeps the exact byte-identical v41/v50 target and all target-builder/teacher/config
  constants unchanged, and tests a fixed symmetric dual-geometry readout objective combining
  the v41 Huber coordinate supervision with the v50 Lorentz tangent-chart geometry.

## Frozen target and base objective

- Target `results/research/motifgraphsid/motifgraphsid_target_v51_hyperbolic.npz` is a
  byte-identical copy of v41/v50 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`.
- Base mechanism/objective is v41: v3-exact full-catalog 9913 Euclidean CE + valid-catalog 9885
  stop-gradient unit-fused Lorentz prototype CE + unit-weight attention-weighted probability-mean
  Euclidean reverse consensus; exported target remains v41 unit fused directions, effective rank
  24.60, coverage 0.99627.
- RQ-VAE training config frozen: 4 cards, BATCH_SIZE_PER_RANK=4096, global batch 16384, 1000
  epochs, seed 42, STRUCTURE_ENABLED=True, STRUCTURE_WEIGHT=0.05, curvature c=1.

## Mechanism change: symmetric dual-geometry readout loss

- Let `q_i = sum_{l=1}^3 q_i^(l)`, `p_i = head(q_i)`, `t_i` frozen unit target tangent.
- v51 replaces the pure Huber / pure Lorentz readout loss with fixed symmetric 0.5/0.5 mixture:
\[
\mathcal L_{\mathrm{dual\text{-}readout}}
= w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
\left[
\frac12\,\operatorname{Huber}_{\delta=1}(p_i-t_i)
+\frac12\,d_{\mathbb H,c=1}(p_i,t_i)
\right],
\quad w=\text{STRUCTURE\_WEIGHT}=0.05,
\]
  where the stable elementwise c=1 Lorentz tangent-chart distance is:
\[
d_{\mathbb H,c=1}(p_i,t_i)=2\,\operatorname{asinh}\sqrt{
\sinh^2\!\left(\frac{\|p_i\|-\|t_i\|}{2}\right)
+\frac12\sinh\|p_i\|\sinh\|t_i\|(1-\cos(p_i,t_i))+\varepsilon^2},
\quad \varepsilon=10^{-6}.
\]
- Weights are fixed constants `0.5/0.5`, no learned or tunable parameters; `delta=HUBER_DELTA=1.0`,
  `eps=1e-6`, curvature 1.0.
- Forward/backward/stop-gradient boundary: target tangent is detached/frozen; gradient flows only
  to `head(q_i)` and cumulative quantized embeddings (`rq`/encoder); invalid rows masked; never
  mixes across batch items; weight=0 or empty mask returns graph-connected zero. Main reconstruction/
  quantization loss, codebook/Sinkhorn assignments, reverse-consensus teacher unchanged.

## Verification (TDD)

- New failing test before implementation: dual loss equals
  `weight * (0.5*Huber_delta + 0.5*Lorentz_tangent_distance)` on valid rows, differs from both
  pure Huber and pure Lorentz losses, target.grad is None after backward, head and encoder receive
  finite nonzero gradients, weight=0/empty mask return zero.
- Wiring test confirms `dual_geometry_structure_distillation_loss(` is used and old
  `hyperbolic_structure_distillation_loss`/`structure_distillation_loss` call sites are absent.
- Full v51 suite: 56 passed; one formal Stage2/Stage3 run only; compare v3/v41/v38 via Stage4.
