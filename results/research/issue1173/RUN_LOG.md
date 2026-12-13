# Issue #1173 run log

- **Mode:** FROZEN.
- **Read:** issue #1173, `V63_GATE.md`, v63 hypothesis/contract/operator/tests,
  v62 target identity and reciprocal graph.
- **Fixed:** right-singular convention (`Vt[0]`), degeneracy/sign/tie no-op rules,
  certified Chebyshev upper bound, dense/sparse `expm` checks, end-to-end
  zero-flow, whole-row multiset assertions, known-graph truth table, real-graph
  preflight.
- **Tests:** `9 passed` in `pytest_v63.txt`; exit 0.
- **Real graph:** reciprocal-forward `A=B.*B^T`, `3,578` edges, `1,580` moved
  rows, Pearson `0.0519684904`, Spearman `0.0512591990`.
- **Spectral:** `lam0=1.9999999999999987`, `lamk=1.999999999999998`,
  `lamU=max(...)`; bound passes.
- **Not run:** Stage2, SID export, Stage3, Stage4, R2, training, rerun, tuning,
  threshold scan, Stage3 rerank or inference postprocess.
