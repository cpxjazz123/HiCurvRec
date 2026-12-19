# MotifGraphSID v117 Live-Prototype Hyperbolic Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded; main CE prototype stop-gradient boundary preserved).

## Mechanism Change (one hypothesis)

Build on accepted v111 and keep its Euclidean-absent structure: one attention-weighted hyperbolic reverse-consensus term over the self-excluded valid prototype support $P=9885$ with LIVE per-view teacher views, DETACHED normalized attention weights, directed forward `KL(teacher||student)`, and fixed unit weight 1.0. Change only the fused-prototype stop-gradient inside the consistency term: both the per-view teacher logits and the fused-anchor student logits use the same LIVE fused prototype tensor $Z^{\mathrm{fused}}[P]$ (no detach on prototype rows in consistency). The main stop-gradient prototype CE remains unchanged and still detaches prototypes.

- Per-view teacher logits from LIVE view directions against LIVE fused prototypes:
  $$\ell_{i,v,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(z_j^{\mathrm{fused}})\right),\qquad
    p_{i,v}^{\mathrm{H}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H,teacher}}\right).$$
- Detached normalized attention weights aggregate live per-view probabilities in probability space:
  $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
    p_i^{\mathrm{H,attn}}=\sum_v w_{i,v}\,p_{i,v}^{\mathrm{H}}.$$
- Live fused-anchor Lorentz prototype student against the same LIVE fused prototypes:
  $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(z_j^{\mathrm{fused}})\right),\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
- Directed reverse-consensus objective:
  $$L_{\text{live-proto-rev-H}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(p_i^{\mathrm{H,attn}}\,\|\,q_i^{\mathrm{H,fused}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+\mathcal 1.0\,L_{\text{live-proto-rev-H}}.$$
  No Euclidean reverse-consensus branch; no confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions. The consistency helper reads LIVE fused prototype rows $Z^{\mathrm{fused}}[P]$ for both teacher per-view logits (against live per-view directions) and fused-anchor student logits, with the anchor self column masked.
- Backward: consistency gradients reach live view projections, live fused anchor rows, and all LIVE fused prototype rows in $P$ through both teacher and student logits. Attention weights remain detached and receive zero consistency gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries (main prototype CE still detaches prototypes). Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid prototype support $P$ per anchor; KL is nonnegative and finite; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v117: (a) exact live-prototype formula and stop-gradient boundary for `attention_weighted_live_view_live_prototype_reverse_consensus_lorentz_consistency_loss`, verifying live view gradients on anchor rows only, live fused-anchor gradients, live prototype-row gradients, zero attention gradient, and untouched non-prototype/non-anchor rows; (b) training loss decreases and reports `ATTENTION_WEIGHTED_LIVE_VIEW_LIVE_PROTOTYPE_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, Euclidean reverse-consensus branch absent, hyperbolic branch present at weight `1.0`, live view teacher flags true, detached attention flags true, live prototype consistency flag true and prototype gradient true, main stop-gradient prototype CE preserved, v3 main unchanged, unit-norm fused coordinates; (c) active trainer identity and mechanism string.
- TDD red before implementation: `2 failed, 1 passed` (`v117_tdd_red.txt`); targeted mechanism tests after implementation: `3 passed` (`v117_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108-v116 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v117_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v117_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus live-prototype hyperbolic reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `cbc381f88f11100f040073b2b30a2f409d0fe8adbc1499d18cd84128cf1a9919`, content digest `621b1349ab34cfb3f3e3de09dd784d21752327ab1cd125b47196b104aff3468e`; 500 epochs, `initial_loss=18.220360`, `final_loss=15.391754`; training top1/top5/top10 `0.048799/0.130428/0.177125`; outer-validation top1/top5/top10 `0.030627/0.077963/0.100214`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.132183`, effective rank `17.708742`, top1 variance fraction `0.118615`.
