## Closed: v57 first stage complete; degree-equivalence gate FAIL

- Standard augmented Forman `F=4-d_i-d_j+3T`; signed `Fhat`; `t_C` per component.
- Target SHA `11131b3589df9ddcb6912ce894f3d66c406ed6837cbf7b5aece251e2f8789cab`.
- 9 target tests and 73 full-tree tests pass.
- Edge-level `Spearman(Fhat, d_i+d_j) = -0.966963`, above the pre-registered
  `0.9` hard gate. v57 is not distinguishable from degree weighting; no
  Stage2/SID/Stage3/Stage4/R2/training.
- v55/v56 are marked as custom `2-T` curvature, not Forman-Ricci.
- Next mechanism (outside this Issue): v58 degree-orthogonalized Forman.
