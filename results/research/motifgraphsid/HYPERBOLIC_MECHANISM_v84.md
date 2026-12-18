# MotifGraphSID v84 Prototype-Support Attention Reverse Consensus Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 exact dual-geometry next-item ranking base: unit-temperature sum of
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).

## Mechanism Change (one hypothesis)

- Replace the v41 full-catalog attention-weighted Euclidean reverse-consensus term with a **prototype-support self-excluded** counterpart on the same `9885` valid prototype support $P$ used by the Lorentz prototype CE.
- For each batch anchor $i \in A$:
  - Detached candidate-table probe restricted to $P$: $W^{\mathrm{det}}_P = \operatorname{sg}(W_c[P])$. Self mask: $M_{i,j}=1[j=i]$.
  - Detached per-view teacher Euclidean distribution over $P$:
    $$p_{i,v}^{\mathrm{view}}=\operatorname{softmax}\!\left(
      \operatorname{sg}(z_{i,v}^{\mathrm{dir}}) (W^{\mathrm{det}}_P)^\top
      \text{ with self logits masked to } -10^9\right),$$
    and attention-weighted probability mean
    $$p_i^{\mathrm{views}}=\sum_v \frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}\,p_{i,v}^{\mathrm{view}}.$$
  - Live fused Euclidean student over the same $P$ with self logits masked:
    $$q_i^{\mathrm{E}}=\operatorname{softmax}\!\left(
      z_i^{\mathrm{fused}}(W^{\mathrm{det}}_P)^\top
      \text{ with self logits masked to } -10^9\right).$$
  - Prototype-support self-excluded reverse consensus:
    $$L_{\text{attn-rev}}^{\mathrm{proto}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}(p_i^{\mathrm{views}}\|q_i^{\mathrm{E}}),$$
    with a `1e-12` clamp only inside `log(p)` for numerical safety.
- Total ranking loss:
  $$\mathcal L_{\text{fusion}} =
    \mathcal L_{\text{CE,euclid,full}} +
    \mathcal L_{\text{CE,prototype,Lorentz}} +
    1.0\,\mathcal L_{\text{attn-rev}}^{\mathrm{proto}}.$$
  No v82 reverse cross-geometry term; the hyperbolic geometry remains the stop-gradient Lorentz prototype CE sharing the identical self-excluded support. Fixed unit consistency weight, no new tunable hyperparameter, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views` computes unit per-view directions and masked attention, producing unit fused directions; `stop_gradient_prototype_hyperbolic_logits` computes detached-prototype Lorentz logits; `attention_weighted_reverse_consensus_prototype_support_euclidean_consistency_loss` constructs the attention-weighted per-view teacher softmaxes over $P$ with self exclusion and evaluates the live fused Euclidean student softmax over the same $P$.
- Backward: teacher attention weights, per-view directions and candidate-table probe are detached; only live fused anchor rows in the student distribution receive consistency gradients. Candidate-table weights, view projections and attention weights receive zero consistency gradient; non-anchor fused rows receive zero consistency gradient. Main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original gradients.
- Conservation/boundaries: teacher and student are probability distributions over the identical self-excluded valid-prototype support $P$, so $L_{\text{attn-rev}}^{\mathrm{proto}}\ge 0$ and vanishes iff the live fused Euclidean student matches the detached attention-weighted per-view teacher on $P$. Hyperbolic geometry appears only in the stop-gradient Lorentz prototype next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation/test labels are used in training.

## Verification

- TDD tests written before implementation (`v84_tdd_red.txt`, 3 failed): (a) exact prototype-support self-excluded attention-weighted KL formula and stop-gradient boundary for `attention_weighted_reverse_consensus_prototype_support_euclidean_consistency_loss` (detached attention/views/table teacher, anchor-only fused gradient, zero candidate/view/attention grad); (b) training loss decreases and reports `PROTOTYPE_SUPPORT_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, support space `valid_prototype_catalog_euclidean_logits_self_excluded`, aggregation `attention_weighted_probability_mean`, `reverse_consensus_self_exclusion=True`, `prototype_support_aligned_reverse_consensus=True`, `cross_geometry_consistency=False`, fixed consistency weight 1.0, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v84_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76/v77/v78/v79/v80/v81/v82/v83 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v84_hyperbolic.npz`; sha256 `d12c613ee9c6ca7e61e29525ce49ddf2c61d5b2300885bcf6dd80684fd80fe3a`, digest `7dd6cd840d9dd39e88cc0ebcb5d37889d84e36058e76bf0295aaa2a7eb087613`, bound in `motifgraphsid.py` after the frozen build.
- 24,734 training events (38 dropped), 9,913 full catalog / 9,885 valid prototypes (consistency support 9,885), valid coverage 9,885/9,922; fusion loss `18.216214 -> 15.792592`, training top10 `0.24210`, outer validation top10 `0.096209`; target effective rank `24.6387`, mean pairwise cos `0.03594`, norms within `[1-1.8e-7, 1+1.2e-7]`; trainer reports prototype-support self-excluded attention reverse consensus over the same 9,885 support as the stop-gradient Lorentz prototype CE, detached teacher attention/views/candidate-table probe (`reverse_consensus_self_exclusion=True`, `prototype_support_aligned_reverse_consensus=True`, `cross_geometry_consistency=False`).
