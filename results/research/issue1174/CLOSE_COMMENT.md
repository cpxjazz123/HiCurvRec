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
- **Receipts reconciled:** log and tracked copy both `10 passed` with SHA
  `fd1960e1dedbb5bb751e5b19f8e6d08e78bb8e4c71fd42df84c3b79dca5e07a3`;
  both Stage3 final-test paths exist and are byte-identical.
- No Stage2/SID/Stage3/Stage4/R2, training, rerun, tuning, rerank or
  postprocess. v62 remains frozen.
