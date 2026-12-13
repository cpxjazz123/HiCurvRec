Issue #1158 completed: v60 freeze + G1-G4 admission + complete v61 hypothesis.

- Corrected #1157's non-offline reopening clauses; added G1 (L1/L2 token columns
  both 0/9,922), G2 (Jaccard exposure), G3 (per-query dump pre-authorization;
  COUNT_ONLY underpowered), G4 (explicit L3|L2-up/L1-down causal explanation).
- Frozen the v60 family and current curvature prefix-residual route.
- Filed a complete, non-tuning, Stage-2-only v61 hypothesis:
  **L3-diffusion (Curvature-Consistent L3 Residual Reassignment)** in
  `results/research/issue1158/V61_HYPOTHESIS.md`; col1/col2 are copied from
  Phase-1, only col3 can change; eta=0 or all kappa constant returns the exact Phase-1 target and SID.
- G1 control: v60g col1 0/9,922 but col2 7,127/9,922, so it fails G1 as expected.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank, or tuning was run.
- Evidence: `results/research/issue1158/`.
