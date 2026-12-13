## #1173 closure

- Right-singular convention unified to `Vt[0]`; degenerate top singular
  values, singleton/rank-deficient cells are no-ops; sign and projection ties
  are deterministic.
- Spectral bound fixed: reciprocal graph `lam0=1.9999999999999987`,
  `lamk=1.999999999999998`; `lamU=max(...)` is asserted and used for both
  Chebyshev heat kernels. Dense `expm` on a connected fixture and sparse
  `expm_multiply` on the real graph both pass `<=1e-10`.
- Prototype tests: `9 passed`, exit 0 (`pytest_v63.txt`). Covers end-to-end
  zero flow (`eta=0`, all `kappa=0`, all `kappa=c`), whole-row multiset per
  `(L1,L2)` cell, exact `F/F_orth` truth table, and real-graph preflight
  (`1,580` moved rows; Pearson `0.0519684904`, Spearman `0.0512591990`).
- Stage3 trainer/beam/final-test/checkpoint/SID paths and the pytest log SHA
  are recorded in `TOOL_CHAINS.json`.
- v62 remains frozen. No Stage2/SID/Stage3/Stage4/R2, training, rerun, tuning,
  rerank or postprocess was run. The v63 written gate passes; a separate
  mechanism-implementation issue is required before any run.
