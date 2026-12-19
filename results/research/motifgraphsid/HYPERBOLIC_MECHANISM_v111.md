# MotifGraphSID v111 Attention-Weighted Live-View Hyperbolic Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded).

## Mechanism Change (one hypothesis)

Remove the v109/v110 Euclidean reverse-consensus branch and use a single attention-weighted hyperbolic reverse-consensus KL over the self-excluded valid prototype support $P=9885$ at fixed unit weight 1.0, but keep the **per-view teacher views live** (attention weights remain detached, fused prototypes remain detached, and the live fused-anchor student remains live).

- Per-view teacher logits from LIVE view directions against detached fused prototypes:
  $$\ell_{i,v,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    p_{i,v}^{\mathrm{H}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H,teacher}}\right).$$
- Detached normalized attention weights aggregate live per-view probabilities in probability space:
  $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
    p_i^{\mathrm{H,attn}}=\sum_v w_{i,v}\,p_{i,v}^{\mathrm{H}}.$$
- Live fused-anchor Lorentz prototype student over the same self-excluded support $P$:
  $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
  The student reuses the live stop-gradient prototype CE logits over the same support.
- Directed reverse-consensus objective:
  $$L_{\text{attn-rev-H,live}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(p_i^{\mathrm{H,attn}}\,\|\,q_i^{\mathrm{H,fused}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+1.0\,L_{\text{attn-rev-H,live}}.$$
  No Euclidean reverse-consensus branch; no confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions. The helper computes per-view Lorentz prototype logits from live view directions against detached fused prototypes with the anchor self column masked, aggregates live per-view probabilities with detached normalized attention weights to form the teacher, and computes the live fused-anchor Lorentz prototype student reusing live stop-gradient prototype CE logits.
- Backward: because the teacher views are live, reverse-consensus gradients reach live view projections through the teacher distributions and live fused anchor rows through the student distributions. Attention weights, fused prototypes and candidate table receive zero reverse-consensus gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid prototype support $P$ per anchor; KL is nonnegative and finite; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v111: (a) exact formula and stop-gradient boundary for `attention_weighted_live_view_reverse_consensus_lorentz_consistency_loss`, verifying live view gradients on anchor rows only, live fused-anchor gradients, zero attention gradient, and identical value when reusing live prototype logits; (b) training loss decreases and reports `ATTENTION_WEIGHTED_LIVE_VIEW_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, Euclidean reverse-consensus branch absent, hyperbolic branch present at weight `1.0`, live view teacher flags true / attention detached, prototype stop-gradient, v3 main unchanged, unit-norm fused coordinates; (c) active trainer identity and mechanism string.
- TDD red before implementation: `3 failed` (`v111_tdd_red.txt`).
- Targeted mechanism tests after implementation: `3 passed` (`v111_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108/v109/v110 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v111_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v111_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus attention-weighted live-view hyperbolic reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `8e5b0323f9036fc8b7a8247d62ff09b667cfa042d1a7ea62e9af3449df88d9f2`, content digest `ce9a50c73d9627530010e5b89b749522a2a4627f00336b38dee9cd04058e2b9d`; 500 epochs, `initial_loss=18.220276`, `final_loss=15.396480`; training top1/top5/top10 `0.048476/0.130104/0.177084`; outer-validation top1/top5/top10 `0.030869/0.078165/0.099972`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.132475`, effective rank `17.564363`, top1 variance fraction `0.120013`.
