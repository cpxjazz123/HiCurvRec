# MotifGraphSID v116 Symmetric Unit-Budget Dual-Geometry Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded).

## Mechanism Change (one hypothesis)

Combine the strongest overall reverse-consensus branch (v41 Euclidean) with the accepted hyperbolic branch (v111 live-view hyperbolic) under a fixed symmetric 0.5/0.5 total unit consistency budget (sum = 1.0, no weight search):

1. **v41 Euclidean branch (weight 0.5)** over full catalog $C=9913$ with NO self mask: detached view directions and detached attention weights form per-view Euclidean softmax distributions; detached candidate-table probe forms the live fused-anchor Euclidean candidate-table student; directed `KL(teacher||student)`.
2. **v111 hyperbolic branch (weight 0.5)** over self-excluded valid prototype support $P=9885$: LIVE per-view teacher view directions against detached fused prototypes with detached normalized attention weights; live fused-anchor Lorentz prototype student reusing live stop-gradient prototype CE logits; directed forward `KL(teacher||student)`.

Combined objective:

$$L_{\text{dual}}=\tfrac12\,\operatorname{KL}\!\left(p_i^{\mathrm{E,attn}}\,\|\,q_i^{\mathrm{E}}\right)+\tfrac12\,\operatorname{KL}\!\left(p_i^{\mathrm{H,attn}}\,\|\,q_i^{\mathrm{H,fused}}\right),$$

$$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+1.0\,L_{\text{dual}}.$$

No confidence weighting, mixture search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` exposes masked attention, live view directions and unit fused directions. The Euclidean branch uses detached view directions with detached attention and detached candidate-table probe against the live fused-anchor Euclidean student. The hyperbolic branch uses live view directions against detached fused prototypes with detached attention and the live fused-anchor Lorentz student reusing live stop-gradient prototype CE logits.
- Backward: consistency gradients reach live fused anchor rows from both branches and live view projections from the hyperbolic branch only. Attention weights, candidate-table probe and fused prototypes receive zero consistency gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: each branch is a valid probability distribution over its declared support; both KLs are nonnegative and finite; fixed symmetric branch weights 0.5/0.5 summing to 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v116: (a) exact combined formula and stop-gradient boundary for `attention_weighted_symmetric_dual_geometry_reverse_consensus_loss`, verifying equal 0.5/0.5 weighting, live fused-anchor gradients, live view gradients only from hyperbolic branch, zero attention gradient, zero candidate-table gradient; (b) training loss decreases and reports `ATTENTION_WEIGHTED_SYMMETRIC_DUAL_GEOMETRY_REVERSE_CONSENSUS_MODEL`, both branches true, branch weights 0.5 each, total consistency weight 1.0, branch-specific detach/gradient flags, prototype stop-gradient, v3 main unchanged, unit-norm fused coordinates; (c) active trainer identity and mechanism string.
- TDD red before implementation: `2 failed, 1 passed` (`v116_tdd_red.txt`); targeted mechanism tests after implementation: `3 passed` (`v116_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108-v115 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v116_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v116_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus symmetric 0.5/0.5 dual-geometry reverse consensus at total unit weight 1.0.
- Frozen build: target sha256 `0fe5720311a75345be6d27279257fa964c09125917ebc9df883cff73b26e7483`, content digest `7d0b69e00336c021ca7e8dd86231ad062142ab4ca01587c90002e6005d8354fb`; 500 epochs, `initial_loss=18.218250`, `final_loss=15.595823`; training top1/top5/top10 `0.052802/0.144659/0.207205`; outer-validation top1/top5/top10 `0.030546/0.077639/0.099082`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.051438`, effective rank `21.322219`, top1 variance fraction `0.094134`.
