# Issue #290 — diagnosis and pre-training answers

## The prior state

The #289's frontier (P/N/C on the #277 evaluator) is not the #290's starting point: #290 replaces the
mechanism family entirely — the historical r48k2 (P 0.13294103309598007, N 0.008601498927791409,
C 0.0712978403221215, recall@10 0.06476435871098034) and isolates the *sample construction*.

## Measured facts (before any candidate)

1. **The restored source is authentic**: the R2 upload and the git tree are byte-identical
   (`train_rqvae.py` d703b0c6…); the SID 15011afdc…; the recall 0.06476435871098034; #276 entry 115.
2. **The sampling census** (`VERIFY_ORIGINAL.json`): 396,958 training rows; 339,519
   `(seen_history[-1], target)` pairs (57,439 rows have an empty history — exactly the evaluation
   row count); 0 self-pairs; 323,633 distinct pairs (15,886 duplicates); 24,474 sources, 24,524 targets.
3. **The loss semantics**: an in-batch contrastive over the pair batch — the diagonal is the observed
   successor (the positive), every other row's target is a candidate (the implicit negatives);
   duplicate targets are masked; the distance is the frozen asinh Poincaré distance at the pair's
   per-item curvature (the #167 table, GEOMETRY_OFF=False in the frozen run).
4. **The gradient routing**: the behaviour loss reaches the **encoder only**
   (∂/∂encoder = 0.506, ∂/∂codebooks = None for all three levels); one AdamW step moves the encoder
   by 0.5509 with the behaviour weight 0.2 vs 0.5024 recon-only. The issue's C2 is satisfied by the
   original: the behaviour term does update the Encoder — no conflict to escalate.
5. **The §2 curvature study (pre-registered, temporal isolation)**: the early-half graph's sectional
   curvature ranks the late-half persisted transitions above the matched non-persisted ones —
   AUC 0.6921, bootstrap 95 % CI [0.6766, 0.7049]; both directed patterns are HIGHER
   ((1,0): 0.6902; (1,1): 0.6957). Coverage 2500/2500 per side, 15 cells, the CI excludes 0.5 by a
   wide margin. The curvature carries predictive value for the behaviour association; the direction
   is fixed to HIGHER; no claim beyond this AUC.

## The six pre-training answers (R01)

1. **Which problem**: the observed-transition positives are a single sample of the behaviour stream;
   the positives can be enriched with *legal* candidates whose sectional curvature predicts a stronger
   association, without touching the negatives or the loss.
2. **What evidence**: the §2 AUC 0.692 (CI [0.677, 0.705]) measured on held-out-in-time behaviour
   with matched cells; the curvature is not the label and never sees the late edges.
3. **Why the new mechanism acts on it**: the replacement swaps the positive target for the
   highest-curvature legal candidate in the same pre-registered cell, so the contrastive's attraction
   pulls the source toward a candidate the evidence says is more likely to be a true associate.
4. **Substantive difference from failed mechanisms**: this is not a new loss, weight or margin — the
   r48k2's loss, geometry, schedule, codebooks and gradient path are byte-identical; only the pair
   stream's positive targets change, at a pre-registered ratio, with fallback and legality recorded.
5. **The judging metric**: P/N/C on the same-checkpoint SID (the #277 evaluator, 57,439 rows) versus
   the frozen r48k2's P/N/C; the replacement cannot be judged by loss alone.
6. **If it fails, the knowledge gained**: whether the curvature-guided positives change the L1
   partition's behavioural purity (P/N) and the collision C at the *given* r48k2 training regime,
   which separates "sample selection quality" from the mechanism's training effect; the measured
   deltas will pick the next ratio (or, on a negative direction, refute the replacement's value).

## The contract of the round (R01)

* The tree `stage2_RQ-VAE/TIGER_r48c10_rq` = the restored r48k2 + `curvature_pairs.py` (the
  positive replacement at 10 %). The frozen constants: the loss, the geometry κ table, the codebooks,
  the weights (0.20), the temperature (0.07), the ramp (1500→3000), the optimiser, the clip, seed 42,
  3000 epochs, the item batch and the pair batch at the original *global* sizes (16,384 / 8,192)
  because one GPU is visible (recorded deviation, the data order aside).
* The single change: 10 % of the pairs' positives replaced by the pre-registered curvature candidate.
* The judgement: one checkpoint-bound SID; strictly beat P 0.13294103309598007, N 0.008601498927791409,
  C 0.0712978403221215; the per-round deltas and the manifest reported; no post-hoc thresholds.
