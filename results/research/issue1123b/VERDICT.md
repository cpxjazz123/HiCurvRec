# VERDICT - Issue #1123b

**PASS_FIRST_STAGE_SYMMETRIC_ZERO_MODE**

- D1-D4 fixed: `P0=v v^T` with `v=D^{1/2}1/sqrt(V)`, not uniform `mu_C`.
- `P0 Z'=P0 Z` error `2.44e-14`; after standardization `2.41e-14`.
- `beta=0` is Phase 1 bitwise; 223/235 components are not collapsed.
- Per-component `H_t` symmetric/PSD/finite; beta in `[0,1)`.
- 235 components; target rank 32; valid 2,052; target SHA `a89e8ef2...`.
- Full tree tests: **71 passed**; stale tree identity removed.
- No Stage2/SID/Stage3/Stage4/R2/replay/training.
