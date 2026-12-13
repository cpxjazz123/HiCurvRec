# Issue #1158 verdict

**COMPLETE_READY_FOR_V61_IMPLEMENTATION.**

- #1157's two non-offline reopen clauses are corrected in
  `G1_G4_ADMISSION.md`; G1-G4 are pre-launch, machine-checkable/reviewable.
- v60 family/current curvature prefix-residual route is frozen.
- Complete v61 hypothesis `V61_HYPOTHESIS.md` (L3 diffusion) satisfies G1-G4 in design:
  frozen col1/col2, L3 **curvature-diffusion target** (no additive selection
  distance), Jaccard reporting, per-query dump pre-authorization, and an explicit
  causal trade-off explanation.
- The v60g control fails G1 (col2 7,127 mismatches) and is only a negative
  control, not the v61 candidate.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank, or tuning was run.
