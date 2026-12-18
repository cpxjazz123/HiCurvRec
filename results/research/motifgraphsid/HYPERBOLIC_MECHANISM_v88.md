# MotifGraphSID v88 Self-Excluded Full-Catalog Euclidean CE and Attention Reverse Consensus Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3/v41 dual-geometry next-item ranking base: full-catalog 9913 Euclidean CE plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded), plus v87 self-excluded full-catalog attention-weighted Euclidean reverse consensus.

## Mechanism Change (one hypothesis)

- Keep v87 self-excluded full-catalog attention-weighted Euclidean reverse consensus exactly: detached per-view full-catalog softmaxes and live fused Euclidean student logits both mask the anchor self candidate column to $-\infty$ and normalize over the 9912 full-catalog-minus-self rows; teacher/view/attention/candidate-table probe are detached and only live fused anchor rows receive consistency gradients.
- Keep stop-gradient Lorentz prototype CE self-excluded exactly.
- Extend anchor-self exclusion to the main full-catalog Euclidean cross-entropy with a deterministic target-aware identity mask:
  - Map each event anchor global item id to its full-catalog candidate column $c_{\mathrm{self}}(i)$.
  - Build the identity mask for row $i$ and candidate column $j$:
    $$M_{i,j}=\mathbf{1}\!\left(j=c_{\mathrm{self}}(i)\ \land\ t_i\ne c_{\mathrm{self}}(i)\right),$$
    where $t_i$ is the held-out target candidate column. If the target column equals the anchor self column (repeat item), leave the self logit unmasked so the positive target stays finite.
  - Main full-catalog Euclidean logits and cross-entropy:
    $$z_{i,j}=z_i^{\mathrm{fused}}\cdot W_{c,j},\qquad
      \ell^{\mathrm{CE,self-excl}}_i=
      -\log\frac{\exp(z_{i,t_i})}
      {\sum_{j\ne c_{\mathrm{self}}(i)\ \text{if }t_i\ne c_{\mathrm{self}}(i)}\exp(z_{i,j})}.$$
  - No tunable parameter is added; when $t_i\ne c_{\mathrm{self}}(i)$ the self candidate column contributes exactly zero probability.
- Total ranking loss:
  $$\mathcal L_{\text{fusion}} =
    \mathcal L_{\text{CE,euclid,full-self-excl}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{attn-rev}}^{\text{self-excl-full}}.$$
  Main full-catalog Euclidean CE now shares anchor-self exclusion semantics with the v87 attention reverse consensus and the stop-gradient Lorentz prototype CE; no confidence weighting, no v82/v84/v85 support/cross terms, fixed consistency weight 1.0, no new tunable hyperparameter, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; `self_excluded_full_catalog_euclidean_cross_entropy` computes live fused-anchor Euclidean logits against candidate table, applies the deterministic target-aware self mask (masking self only for rows with $t_i\ne c_{\mathrm{self}}(i)$), and returns cross-entropy; `stop_gradient_prototype_hyperbolic_logits` computes detached-prototype Lorentz logits; the v87 self-excluded attention consensus helper computes detached teacher $p_i$ and live fused Euclidean student distribution over $C\setminus\{i\}$.
- Backward: main full-catalog masked CE sends gradients to live fused anchor rows and candidate-table rows for non-masked columns; self candidate column receives zero gradient only on rows where it is masked; prototype CE retains its stop-gradient prototype boundary; attention consensus teacher probabilities, view directions, attention weights and candidate-table probe are detached, and consistency gradients reach only live fused anchor rows. No target-aware mask uses validation/test labels; only the training batch anchor/target columns and causal mapping are used.
- Conservation/boundaries: main CE probabilities are over full catalog minus self for $t_i\ne c_{\mathrm{self}}(i)$ and full catalog (including self target) for repeat targets; all logits finite; masked self columns zero probability; teacher and student consensus distributions use the same 9912-row support per anchor. Hyperbolic geometry appears only in the stop-gradient Lorentz prototype next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation/test labels are used in training.

## Verification

- TDD tests written before implementation (`v88_tdd_red.txt`, 4 failed): (a) exact target-aware self-excluded main Euclidean CE formula and gradients for target-different rows; (b) repeat-target case where target equals anchor self leaves self logit finite and unmasked; (c) training loss decreases and reports `SELF_EXCLUDED_FULL_CATALOG_EUCLIDEAN_AND_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, self-excluded main CE flag, target-aware identity mask flag, self-excluded consensus flags, no confidence/cross terms, unit-norm fused coordinates; (d) active trainer identity `TIGER_2018_motifgraphsid_v88_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76-v87 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v88_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v88_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports target-aware self-excluded main full-catalog Euclidean CE plus v87 self-excluded full-catalog attention reverse consensus plus stop-gradient Lorentz prototype CE, no confidence weighting and no v82/v84 support/cross terms.
