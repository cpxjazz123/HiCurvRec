# MotifGraphSID v123 Detached-Teacher-View Attention-Weighted Live-View Hyperbolic Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded; main CE prototype stop-gradient boundary preserved).

## Mechanism Change (one hypothesis)

Build on the accepted v111 attention-weighted probability-space boundary and return from v122's geometric mean to v111's **attention-weighted arithmetic probability mean** teacher, with the v111 self-excluded valid prototype support $P=9885$, fixed unit consistency weight $1.0$, directed forward KL, live fused-anchor Lorentz student reusing the live stop-gradient prototype CE logits, detached normalized attention weights, detached fused prototypes, and Euclidean-absent reverse-consensus branch. Change only one stop-gradient boundary: **detach only the per-view teacher view anchor directions**, leaving attention weights detached, fused prototypes detached, and the live fused-anchor student unchanged. This tests whether removing live teacher-view gradients in the self-excluded prototype teacher improves next-item ranking over v111.

- Per-view teacher distributions over the self-excluded valid support $P$ use **stop-gradient** view anchor directions against detached fused prototypes:
  $$\ell_{i,v,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad j\in P,\; j\ne\mathrm{self}(i),$$
  $$p_{i,v,j}^{\mathrm{H}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H,teacher}}\right).$$
- Detached normalized attention weights aggregate the live per-view probabilities by arithmetic probability-space mean:
  $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
    p_{i,j}^{\mathrm{H,attn}}=\sum_v w_{i,v}\,p_{i,v,j}^{\mathrm{H}}.$$
- Live fused-anchor Lorentz student against the same DETACHED fused prototypes, reusing the live stop-gradient prototype CE logits with the same self mask:
  $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
- Forward-KL reverse-consensus objective:
  $$L_{\text{rev-H}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(p_i^{\mathrm{H,attn}}\,\|\,q_i^{\mathrm{H,fused}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+\mathcal 1.0\,L_{\text{rev-H}}.$$
  No Euclidean reverse-consensus branch; no confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter. Teacher view directions are detached instead of live; teacher attention weights and fused prototypes remain detached; the fused-anchor student remains live.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces live per-view directions, masked attention and live fused directions. The consistency helper computes per-view log-probabilities from detached view anchor rows against detached fused prototypes with the anchor self column masked, forms the detached-attention weighted arithmetic mean of per-view probabilities, computes the live fused-anchor Lorentz student, and evaluates forward KL `sum_j p_j (log p_j - log q_j)`.
- Backward: within the consistency helper, gradients reach live fused anchor rows only; teacher view directions, attention weights and fused prototype rows receive zero consistency gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid prototype support $P$ per anchor; arithmetic teacher mean stays normalized over the same support; forward KL is nonnegative and finite; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v123: detached-teacher-view arithmetic probability-mean formula and stop-gradient boundary for `attention_weighted_live_view_detached_teacher_reverse_consensus_lorentz_consistency_loss` verifying live fused-anchor gradients only, zero non-anchor fused gradient, zero direct view gradient, zero attention gradient, and recomputation equivalence with `prototype_logits=None`; training loss decreases and reports detached-teacher flags with Euclidean branch absent and hyperbolic branch present; active trainer identity.
- TDD red before implementation: `3 failed` (`v123_tdd_red.txt`); targeted mechanism tests after implementation: `3 passed in 32.90s` (`v123_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108-v122 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.
- Full candidate-tree suite after target binding: `100 passed in 83.80s` (`v123_pytest_full.txt`).

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v123_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v123_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus detached-teacher-view attention-weighted arithmetic probability-mean live-view hyperbolic reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `3393a562adb5cd5faff6089a76735e6d05aadd664619b31ab2068154c75c63db`, content digest `7220ef404e60610d3d832291c313b00bc6c4dec7ad5e657a39a962b934964851`; 500 epochs, `initial_loss=18.220319`, `final_loss=15.364249`; training top1/top5/top10 `0.050012/0.134754/0.183957`; outer-validation top1/top5/top10 `0.030505/0.078488/0.100295`; target coordinates effective rank `18.744121`, mean pairwise cosine `0.128811`, top1 variance fraction `0.112065`.
- Frozen build statistics are recorded in `motifgraphsid_target_v123_hyperbolic_stats.json` and `v123_build_target.txt`.
