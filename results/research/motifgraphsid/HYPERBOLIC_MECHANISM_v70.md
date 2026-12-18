# MotifGraphSID v70 Hyperbolic Reverse-Consensus View-Fusion Target

## Motivation (v69 assignment/readout diagnostic + plateau of readout variants)

- v41 remains the overall best Stage3 R@10/R@5 (`R@10 .106168`, `R@5 .084733`,
  `L3|L2 .7699`, full hits `2630`); v54 is the best clean hyperbolic readout
  (`R@10 .105482`, quantizer `quant_error .094341`/effrank `7.139`); v38 is NDCG best.
- v69 reproducible diagnostic (`V69_DIAGNOSTIC_ASSIGNMENT_READOUT_GEOMETRY.json`, sha256
  `3dee4023c4a081673492f8e0d3c89f544d80aff2db9ffe056b79b3875be1e837`) shows across
  v41/v54/v60/v64/v66/v68:
  - v41 pure Huber readout has the strongest full and level-1 alignment (`cos(full)=.6639`,
    `cos(p1)=.5766`, Huber `.0085`, prediction norm `.619`, head effrank `16.51`) and the
    best Stage3 R@10/deep survival;
  - adding explicit residual hyperbolic loss raises `cos(p_res,t_res)` `.386→.534` and
    lowers residual unit Lorentz distance `1.209→1.053`, but lowers `cos(full)`/`cos(p1)`,
    prediction norm, and deep hierarchy; v66/v68 over-align residual and shrink p1
    (target residual projection on p1 `.021→.160`), worsening R@10;
  - v68 active-prototype partially restores L1 occupancy vs v66 (`max bucket 4794→1365`,
    used-row cos `.0001→.182`, L2 prefixes `1622→2413`, L3 triples `8497→8880`) but
    table effrank rises to `18.01`, used/unused norm ratio only `1.153` (`v54 3.963`,
    `v41 2.814`), quantizer effrank `10.10` warning, and Stage3 `L3|L2 .435`/full `2503`
    remain below v54/v41.
- Readout-side residual/prototype variants are therefore exhausted below v41/v54. Target
  builder differences are proven high-leverage: v41 attention-weighted Euclidean reverse
  consensus improved over v38's uniform Euclidean consensus while both use the same
  pure-Huber readout. The missing paper-aligned coupling is to apply the reverse-consensus
  consistency directly to **Lorentz hyperbolic prototype next-item ranking** during motif
  view fusion, which currently only uses Euclidean full-catalog logits for consensus.

## Base and frozen assets

- Base target builder/objective is exact v41: four-node motif views P4/K1,3/C4 from
  prefix-graph diffusion (`SECOND_ORDER=0.5`), rank-32 truncated SVD, masked attention
  `ViewFusion` producing unit fused directions; training loss is
  `CE_euclid(full catalog 9913) + CE_prototype(valid catalog 9885, stop-gradient fused-unit
  Lorentz prototypes, self-excluded) + 1.0 * L_attn-rev_euclid` (attention-weighted
  probability-mean Euclidean reverse consensus, detached teacher). Exported unit fused
  directions are the fixed tangent-space target read by Stage2.
- Base readout/Stage2 trainer is exact v41 pure-Huber structure distillation:
  `L_struct = w * Huber(head(q), t)`, `w=STRUCTURE_WEIGHT=0.05`, `delta=1`, `eps=1e-6`,
  shared linear head `p = W q + b`; no residual or prototype readout loss (v69 shows these
  degrade full/p1 alignment).
- Frozen Stage2 config: 4 cards, `BATCH_SIZE_PER_RANK=4096`, global batch `16384`,
  1000 epochs, seed 42, 3x256 codes of dim 32, Sinkhorn `sk_epsilon=0.003`, `sk_iters=50`,
  KMeans `random_state=42`; Stage3: 150 epochs, beam 20, deterministic protocol unchanged.

## Mechanism change: attention-weighted hyperbolic reverse-consensus consistency

- `ViewFusion.forward_with_views(..., return_attention=True)` returns fused unit tangent
  directions `z_i^fused` (`N x 32`), per-view unit directions `z_i^(v)` (invalid views zero),
  and masked normalized attention `a_i^(v)` over valid views.
- Let `P` be the valid prototype catalog ids (`9885` items), and define stopped fused
  prototype tangents `\tilde z_j = detach(z_j^fused[P])` and self-exclusion mask
  `M_{i,j} = 1[j = anchor_i]` (masked logit `NO_SELF_LOGIT=-1e9`).
- For each anchor event row `i` in a training batch:
  - **Student fused Lorentz logits** (live gradient through fused anchor row):
    \[
    \ell_{i,j}^{\mathrm{fused}} =
    -d_{\mathbb H,c=1}\!\left(z_i^{\mathrm{fused}}, \tilde z_j\right),
    \quad j\in P,
    \]
    using the existing stable origin-tangent-chart distance
    \[
    d_{\mathbb H,c=1}(u,v)=\frac{2}{\sqrt{c}}\operatorname{asinh}\sqrt{
    \sinh^2\!\left(\frac{\|u\|-\|v\|}{2}\right)
    +\frac12\sinh\|u\|\sinh\|v\|\,(1-\cos\angle(u,v))+\varepsilon^2},
    \quad c=1,\ \varepsilon=10^{-6}.
    \]
  - **Detached per-view Lorentz logits** (teacher, no gradient through views/prototypes):
    \[
    \ell_{i,j}^{(m)} =
    -d_{\mathbb H,c=1}\!\left(\operatorname{detach}(z_i^{(m)}), \tilde z_j\right),
    \quad m\in\{P4,K1\text{-}3,C4\}.
    \]
  - Apply the same self-exclusion mask to fused and all per-view logits; compute
    \[
    q_i = \operatorname{softmax}_j(\ell_{i,\cdot}^{\mathrm{fused}}),\qquad
    p_i^{(m)} = \operatorname{softmax}_j(\ell_{i,\cdot}^{(m)}),
    \qquad
    p_i = \sum_m \operatorname{detach}(a_i^{(m)}) p_i^{(m)},
    \]
    with attention weights renormalized over valid views (`sum_v a_i^(v)=1` already holds
    for event anchors with any valid view; clamp denominator `1e-12`).
  - Attention-weighted hyperbolic reverse-consensus consistency:
    \[
    \mathcal L_{\mathrm{hyp\text{-}rev}}
    =\frac{1}{|B|}\sum_{i\in B}\operatorname{KL}\!\left(p_i\,\|\,q_i\right),
    \]
    where `p_i` is detached and `q_i` is live.
- Total view-fusion loss keeps all fixed constants and reuses the existing unit weight
  `REVERSE_CONSENSUS_CONSISTENCY_WEIGHT = 1.0` for the new hyperbolic term (no new tunable
  weight; no temperature change):
  \[
  \mathcal L_{\mathrm{fusion}}
  =\operatorname{CE}_{\mathrm{euclid}}
  +\operatorname{CE}_{\mathrm{prototype\ Lorentz}}
  +1.0\,\mathcal L_{\mathrm{attn\text{-}rev,euclid}}
  +1.0\,\mathcal L_{\mathrm{hyp\text{-}rev}}.
  \]
- Forward/backward/stop-gradient boundary:
  - teacher `p_i`: view directions `z_i^(m)`, fused prototype tangents `\tilde z_j`, and
    attention weights `a_i^(m)` are detached / computed under `torch.no_grad()`; no gradient
    reaches view projections, attention scorers, or prototype construction via the teacher;
  - student `q_i`: live fused anchor rows `z_i^fused` through the hyperbolic distance;
    gradients reach fused anchor rows and through them the fusion projections/attention,
    analogous to the existing Euclidean reverse-consensus KL;
  - main Euclidean CE and stop-gradient hyperbolic prototype CE remain attached exactly
    as v41; candidate table remains detached in the prototype branch; exported unit fused
    directions and the fixed two-stage boundary (learned tangent directions -> frozen linear
    RQ-VAE Huber readout) are unchanged;
  - `p_i` is a convex combination of valid view softmax distributions (nonnegative, sums to
    1); `q_i` is a softmax; KL >= 0; invalid/no-view items are excluded by event filtering
    (`valid_cpu`), self-exclusion uses the same mask in all logits, and `eps=1e-6` keeps
    zero-tangent view directions finite. No validation/test labels are used; only training
    events and the existing valid catalog ids.
- Target builder runs one deterministic 500-epoch v41-style fusion training (`FUSION_EPOCHS=500`,
  `FUSION_BATCH_SIZE=2048`, seed 42) and exports a new v70 target file; target sha256/digest
  are bound in the v70 candidate tree only after construction. Stage2/Stage3 use the v70
  target with the exact v41 pure-Huber readout and frozen configs (one formal run).

## Verification plan (TDD for next round)

1. New failing tests before implementation:
   - exact `attention_weighted_reverse_consensus_hyperbolic_consistency_loss` value vs
     manual fused/view Lorentz logits, self-mask, equal/valid attention mixture and KL;
     differs from v41 Euclidean reverse-consensus KL;
   - teacher detachment: distract/perturb view directions/attention/prototypes and verify
     no gradient to view projections/attention scorers/candidate table; gradient only on
     fused anchor rows; self-excluded positions have masked logits and near-zero probability;
   - invalid/no-view rows and zero-tangent views finite; KL nonnegative and zero iff student
     equals teacher; unit fused target norm unchanged;
   - training loss decreases and stats record hyperbolic reverse-consensus weight `1.0`,
     space `lorentz_prototype_logits`, teacher aggregation `attention_weighted_probability_mean`,
     curvature `1.0`, and unchanged v41 target/readout identity.
2. Build target v70 once with deterministic seed/epochs; verify sha256/content digest and
   save stats; copy candidate tree from v41 tree with ARM_NAME v70 and target constants;
   wiring tests assert pure-Huber readout loss only (no residual/prototype readout term)
   and hyperbolic reverse-consensus function active in target builder.
3. One formal Stage2 (4-card, 1000 epochs) then Stage3 (4-rank, 150 epochs) after tests and
   push; write `stage2_metrics/<sid_sha>.json` before Stage3; run Stage4 MCP vs v3 and
   v41/v54 after Stage3.
4. Acceptance: Stage3 R@10 must exceed v41 `.106168` and preserve deep `L3|L2`/full hits
   with competitive quantizer diagnostics; if R@10 does not exceed v41/v54 or target
   validation paired/hierarchy degrades, mark rejected and record evidence. No seed rerun,
   ablation, or parameter tuning.

## Built target and TDD verification (completed)

- Builder: `results/research/motifgraphsid/build_target_v70_hyperbolic.py`; stats:
  `results/research/motifgraphsid/motifgraphsid_target_v70_hyperbolic_stats.json`;
  target: `results/research/motifgraphsid/motifgraphsid_target_v70_hyperbolic.npz`.
- Target sha256 `ccc3091f8618293b96e61daeb8d5516e483d2e71cc034f7a3ce80cb2c573aebd`,
  content digest `c4a7a5b6a1ddafd9a54645d23bcaed66a36abd0ec048b6ed8c807fbb4dd6d9cd`;
  built once deterministically (`epochs=500`, batch 2048, seed 42, device cuda:0,
  wall ~729 s) with `initial_loss=18.220338`, `final_loss=15.790020`,
  `training_top10=0.245330`, `outer_validation_top10=0.096007`;
  exported unit norm `1.0`, mean pairwise cosine `.036140`, effective rank `24.988`.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v70_hyperbolic_rq/` copied from
  v41 tree with `ARM_NAME=v70`, pure-Huber readout wiring unchanged, new target constants
  bound, and `attention_weighted_reverse_consensus_hyperbolic_consistency_loss` /
  `train_attention_weighted_reverse_consensus_hyperbolic_view_fusion` active.
- TDD red evidence: 3 targeted new tests failed with `AttributeError` for both new
  functions; green evidence: full v70 suite **55 passed in 66.41s** (grad + wiring + math
  + two-rank gloo DDP). Wiring/config/target-identity checks passed.
