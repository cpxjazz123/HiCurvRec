# MotifGraphSID v87 Self-Excluded Full-Catalog Attention Reverse Consensus Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 exact dual-geometry next-item ranking base: unit-temperature sum of
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).

## Mechanism Change (one hypothesis)

- Keep the v41 full-catalog attention-weighted Euclidean reverse-consensus support and teacher form, but make the teacher and student distributions **self-excluded per anchor** on the full catalog (not restricted to prototype support P).
- For each batch anchor $i\in A$, with full catalog $C=9913$ and anchor column index $i$:
  - Detached per-view full-catalog softmax with anchor-self column masked to $-\infty$:
    $$p_{i,v,j}=\begin{cases}
        \operatorname{softmax}_j\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_c)^\top\right), & j\ne i,\\
        0, & j=i,
      \end{cases}$$
    where the softmax is normalized over $C\setminus\{i\}$ (9912 support rows, including both valid prototype and non-prototype candidate rows).
  - Detached attention-weighted teacher:
    $$p_i=\sum_v \frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}\,p_{i,v}.$$
  - Live fused Euclidean student logits with the same anchor-self column masked to $-\infty$:
    $$q_i^{\mathrm E}=\operatorname{softmax}\!\left(
      \operatorname{mask}_{j=i}\!\left[z_i^{\mathrm{fused}}\operatorname{sg}(W_c)^\top\right]\right),$$
    normalized over $C\setminus\{i\}$.
  - Unweighted batch-mean reverse-consensus KL:
    $$L_{\text{attn-rev}}^{\text{self-excl-full}}=
      \frac{1}{|A|}\sum_{i\in A}\operatorname{KL}(p_i\|q_i^{\mathrm E}).$$
- Total ranking loss unchanged in form and total consistency weight:
  $$\mathcal L_{\text{fusion}} =
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{attn-rev}}^{\text{self-excl-full}}.$$
  Main full-catalog Euclidean CE keeps v3 behavior (no self mask); prototype CE keeps its existing self-exclusion; no confidence weighting, no v82/v84/v85 support/cross terms; fixed consistency weight 1.0; no new tunable hyperparameter, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; `stop_gradient_prototype_hyperbolic_logits` computes detached-prototype Lorentz logits; `self_excluded_full_catalog_attention_reverse_consensus_euclidean_consistency_loss` builds the per-anchor anchor-self bool mask, computes detached per-view full-catalog softmaxes over $C\setminus\{i\}$ and attention-weighted teacher $p_i$, and evaluates the live fused Euclidean student log-softmax over $C\setminus\{i\}$ against the same mask.
- Backward: teacher probabilities, view directions, attention weights and candidate-table probe are detached; only live fused anchor rows in the student distribution receive consistency gradients. Candidate-table weights, view projections and attention weights receive zero consistency gradient; non-anchor fused rows receive zero consistency gradient. Main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original gradients.
- Conservation/boundaries: teacher and student are probability distributions over the same 9912-row support for each anchor; self column has exactly zero probability in both; each per-anchor KL is nonnegative; batch-mean KL is nonnegative. Hyperbolic geometry appears only in the stop-gradient Lorentz prototype next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation/test labels are used in training.

## Verification

- TDD tests written before implementation (`v87_tdd_red.txt`, 3 failed): (a) exact self-excluded full-catalog attention KL formula and stop-gradient boundary for `self_excluded_full_catalog_attention_reverse_consensus_euclidean_consistency_loss` (anchor-self zero probability in teacher and student, detach teacher/weights/table, anchor-only fused gradient, zero candidate/view/attention grad); (b) training loss decreases and reports `SELF_EXCLUDED_FULL_CATALOG_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, full-catalog self-excluded space, attention-weighted probability-mean teacher, self-exclusion flags, no confidence weighting, `cross_geometry_consistency=False`, fixed consistency weight 1.0, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v87_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76-v86 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v87_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v87_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports self-excluded full-catalog attention reverse consensus over the same full catalog with detached teacher probabilities, view directions, attention weights and candidate-table probe, no confidence weighting and no v82/v84 support/cross terms.
