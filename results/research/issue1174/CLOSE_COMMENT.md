## #1174 repair closeout

- **Spectral assertion fixed:** `v63_operator.py` uses the independent
  `lamU=2.0` bound, not `max(lam0,lamk)`. Real reciprocal graph:
  `lam0=1.9999999999999987`, `lamk=1.999999999999998`,
  `lamk <= lam0 + 1e-10`.
- **Real `T63` measured:** `72` moved rows, `rel_norm=0.06066315648260001`;
  sign-flip, degenerate, singleton, rank-deficient, and projection-tie tests
  included.
- **Ordering unified:** `CONTRACT.md` now uses `T_kappa`, matching
  `V63_HYPOTHESIS.md` and `v63_operator.py`.
- **Receipts reconciled:** log and tracked copy both `11 passed` with SHA
  `1701ad430daffd565eb355c407ed457626eab1f5a90773ea65d617001b4ed448`;
  both Stage3 final-test paths exist and are byte-identical.
- No Stage2/SID/Stage3/Stage4/R2, training, rerun, tuning, rerank or
  postprocess. v62 remains frozen.
