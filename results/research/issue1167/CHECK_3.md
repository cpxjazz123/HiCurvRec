# Issue #1167 check 3 - tests and invariants

- Candidate test log: `94 passed, 1 warning` (see `tests/pytest_v62.log`).
- `model/*.py` 4/4 byte-identical to the Phase-1 baseline.
- Zero flow: `eta=0`, all `kappa=0`, all `kappa=c` -> `T_v62 == T0` by
  `array_equal`; complete SID = Phase 1.
- Chebyshev `K=64` vs `scipy.linalg.expm` error `<= 1e-10` on the 1,456-node
  component.
- Degree confound Pearson `0.0519684904`, Spearman `0.0512591990`; gate
  `|rho| <= 0.3`.
- Host assets are guarded with `skipif`; no `/tmp` paths are used.
