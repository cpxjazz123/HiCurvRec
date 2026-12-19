# MotifGraphSID v92 Equal Three-Way Attention Reverse Consensus Mixture Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3/v41 dual-geometry next-item ranking base: unit-temperature sum of full-catalog 9913 Euclidean CE (v3 exact unmasked) and valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded via `NO_SELF_LOGIT`).
- v92 combines v41 full-catalog Euclidean attention reverse consensus, v87 full-catalog-minus-self Euclidean attention reverse consensus, and v89 hyperbolic prototype-space attention reverse consensus at fixed symmetric equal 1/3 weights (total consistency weight 1.0).

## Mechanism Change (one hypothesis)

- Component (1), v41 full-catalog Euclidean attention reverse consensus over all 9913 candidate rows:
  $$p_{i,v}^{\mathrm{E}}=\operatorname{softmax}_{j}\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_c)^\top\right),$$
  $$p_i^{\mathrm{E}}=\sum_v\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}p_{i,v}^{\mathrm{E}},\qquad
    q_i^{\mathrm{E}}=\operatorname{softmax}_{j}\!\left(z_i^{\mathrm{fused}}\operatorname{sg}(W_c)^\top\right).$$
  Component: $L_{\text{euc-full}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}(p_i^{\mathrm{E}}\|q_i^{\mathrm{E}})$.
- Component (2), v87 full-catalog-minus-self Euclidean attention reverse consensus:
  - Anchor global item id mapped to its full-catalog candidate column $c_{\mathrm{self}}(i)$; per-view detached full-catalog softmaxes and live fused Euclidean student logits both mask the anchor self candidate column to $-\infty$ and normalize over the 9912 full-catalog-minus-self rows:
    $$p_{i,v}^{\mathrm{E,SE}}=\operatorname{softmax}_{j\ne c_{\mathrm{self}}(i)}\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_c)^\top\right),$$
    $$p_i^{\mathrm{E,SE}}=\sum_v\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}p_{i,v}^{\mathrm{E,SE}},\qquad
      q_i^{\mathrm{E,SE}}=\operatorname{softmax}_{j\ne c_{\mathrm{self}}(i)}\!\left(z_i^{\mathrm{fused}}\operatorname{sg}(W_c)^\top\right).$$
  - Component: $L_{\text{euc-full-minus-self}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}(p_i^{\mathrm{E,SE}}\|q_i^{\mathrm{E,SE}})$.
- Component (3), v89 hyperbolic prototype-space attention reverse consensus:
  - Over valid prototype catalog $P=9885$, prototypes are detached fused-unit directions $\operatorname{sg}(z_j^{\mathrm{fused}})$; anchor self prototype column is masked `NO_SELF_LOGIT` in per-view teacher and student softmaxes.
  - Detached per-view Lorentz prototype teacher softmaxes:
    $$\ell_{i,v,j}^{\mathrm{H}}=-\operatorname{sg}\!\left[d_{\mathrm{Lorentz}}\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}}),\operatorname{sg}(z_j^{\mathrm{fused}})\right)\right],\qquad
      p_{i,v}^{\mathrm{H}}=\operatorname{softmax}_j(\ell_{i,v,j}^{\mathrm{H}}),$$
    $$p_i^{\mathrm{H}}=\sum_v\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}p_{i,v}^{\mathrm{H}}.$$
  - Live fused anchor Lorentz prototype student:
    $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(z_i^{\mathrm{fused}},\operatorname{sg}(z_j^{\mathrm{fused}})\right),\qquad
      q_i^{\mathrm{H}}=\operatorname{softmax}_j(\ell_{i,j}^{\mathrm{H,student}}).$$
  - Component: $L_{\text{hyper-proto-attn}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}(p_i^{\mathrm{H}}\|q_i^{\mathrm{H}})$.
- Fixed symmetric equal-unit-budget mixture:
  $$L_{\text{three-way}}=
    \frac{1}{3}L_{\text{euc-full}}+
    \frac{1}{3}L_{\text{euc-full-minus-self}}+
    \frac{1}{3}L_{\text{hyper-proto-attn}},\qquad
  \mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{three-way}}.$$
  Curvature $c=1$ Lorentz hyperboloid with stable origin tangent-chart `exp_0` distance (eps `1e-6`). Fixed component weights 1/3 each sum to 1.0; no new tunable hyperparameter, no confidence weighting, no v82/v84/v85 cross/support terms, no v88 main-CE self-exclusion changes, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; component (1) computes detached per-view full-catalog Euclidean teacher probabilities and live fused Euclidean student log-probabilities against detached candidate-table probe over all 9913 rows; component (2) computes the same over full-catalog-minus-self 9912 rows with anchor self candidate column masked to $-\infty$ for both teacher and student; component (3) computes detached Lorentz prototype teacher probabilities over $P=9885$ with self prototype column masked `NO_SELF_LOGIT` and live fused anchor Lorentz prototype student log-probabilities against detached fused prototypes; `three_way_attention_reverse_consensus_mixture_loss` returns `(euclid_full + euclid_self + hyper) / 3.0`; prototype CE still uses stop-gradient fused-unit prototypes with `NO_SELF_LOGIT`.
- Backward: in all three components teacher probabilities, view directions, attention weights and candidate/prototype probes are detached; only live fused anchor rows receive consistency gradients (components 1/2 through live fused Euclidean logits against detached table; component 3 through live fused anchor Lorentz distances to detached prototypes). Candidate-table weights receive zero consistency gradient from all three components. Non-anchor fused rows receive zero consistency gradient. Stop-gradient prototype CE boundary remains unchanged; main full-catalog Euclidean CE remains v3 unmasked.
- Conservation/boundaries: component (1) teacher/student are probability distributions over the same full-catalog 9913 rows per anchor; component (2) teacher/student are distributions over the same full-catalog-minus-self 9912 rows; component (3) teacher/student are distributions over the same 9885 prototype catalog with anchor self column masked `NO_SELF_LOGIT`; all KLs are nonnegative and finite; mixture weights are exactly 1/3 each and sum to 1.0. No validation/test labels are used in training. Hyperbolic geometry appears only in next-item ranking objectives (stop-gradient Lorentz prototype CE and hyperbolic prototype-space reverse consensus); RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent directions.

## Verification

- TDD tests written before implementation (`v92_tdd_red.txt`, 5 failed / 4 passed): (a) exact equal 1/3 mixture formula equal to component helpers and stop-gradient boundary for `three_way_attention_reverse_consensus_mixture_loss` (anchor-only fused gradient, zero candidate/view/attention grad for detached inputs); (b) training loss decreases and reports `THREE_WAY_ATTENTION_REVERSE_CONSENSUS_MIXTURE_DUAL_GEOMETRY_MODEL`, three-way mixture flags, 1/3 weights, total consistency budget 1.0, Lorentz curvature 1.0, prototype self-exclusion, no confidence/cross terms, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v92_hyperbolic_rq`, mechanism string and frozen target binding.
- Targeted mechanism tests after implementation: `2 passed, 1 deselected in 35.36s` (`v92_tdd_green_targeted.txt`).
- Full candidate suite: `75 passed in 57.10s` (`v92_pytest_full.txt`).
- Additional full candidate-tree tests cover existing v3/v41/v76-v85/v92 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v92_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v92_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports fixed symmetric 1/3 each mixture of v41 full-catalog Euclidean attention reverse consensus, v87 full-catalog-minus-self Euclidean attention reverse consensus and v89 hyperbolic prototype-space attention reverse consensus, with total consistency weight 1.0, no confidence weighting and no v82/v84/v85/v88 cross/support/main-CE self-exclusion terms.
- Frozen build: 500 epochs, initial loss 18.217584, final loss 15.683194, outer-validation top1 0.030303 / top5 0.077072 / top10 0.098111; target stats completely independent of validation/test fusion events.
