# Issue #312 — RUN_LOG

## Freeze (2026-11-30)

* issue: #312 `Stage2: test curvature-weighted conditional L2 prediction after the target L1`
* body: `results/research/issue312/ISSUE_BODY.md`, sha `6af102685e9d953d`
* INFRA_MODE = `FROZEN`; 2018 dataset; two formal Stage2 groups (curvature vs matched
  co-occurrence aux weights) × 1000 epochs; Stage3 NOT trained here.

## Pre-registered mechanism

* Keep the original Stage2 training (baseline/TIGER_2018_beh_rq); add an independent auxiliary
  branch: h(history last item encoder output) ⊕ e(true target L1) → L2 prediction of the target
  item, where L1/L2 labels and the legal-L2 candidate table come from the frozen reference
  checkpoint (stage2_dcb68899, SID a4aae887…), no backprop into it.
* CE only over legal L2 codes within the given L1; aux head training-only; aux gradient to the
  shared encoder.
* Two arms share transitions, anchors, histories, fixed labels, head, total weight, config; the
  ONLY difference is the per-sample aux weight: conditional sectional curvature vs co-occurrence
  score, distribution-matched within (co-occurrence strength × local structure × target L1),
  same fallback rules.

## Acceptance (frozen)

* Zero-coefficient reproduction of the native loss/gradients; actual-path, shape, frozen-label
  and candidate-legality checks; curvature perturbation check.
* Post-training: reload checkpoint; aux weight response + ablation; exported SID identity.
* Held-out behaviour: given-correct-L1 aux L2 Top-K/rank with paired CIs; a fixed-protocol
  diagnostic probe on the training set comparing each new SID's L2 predictability given its own
  true L1 (K and probe budget frozen before comparison); overall P/N/C via the #277 evaluator
  jointly reported; a pre-frozen protection threshold. Stage3 not trained; SIDs without a bound
  Stage3 record marked untested.

## Probe protocol (frozen before the runs finish)

* Diagnostic probe = the same `_AuxHead` architecture (h(encoder output) ⊕ e(L1) → L2 logits),
  trained on the **train** transitions with the arm's own new SID labels, uniform weights,
  AdamW lr 1e-3, weight decay 0, batch 4096, **10 epochs**, seed 42; the encoder stays frozen.
* Held-out evaluation population = `valid.parquet` (never in training); the given L1 = the true
  L1 of the target under the labels being evaluated (reference SID for the aux-head test; each
  arm's new SID for the probe).
* Metrics: L2 Top-1/3/5/10 and MRR over the legal L2 candidates; paired by row, user-level
  bootstrap 2,000 draws.
