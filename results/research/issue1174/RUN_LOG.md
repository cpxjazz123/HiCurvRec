# Issue #1174 run log

- **Mode:** FROZEN.
- **Read:** issue #1174, v63 operator/contract/tests, issue1173 preflight, Stage3 final-test receipts.
- **Fixed:** independent `lamU=2.0` spectral bound; real `T63` movement test
  (`72` rows, `rel_norm=0.06066315648260001`); sign/degeneracy/tie tests;
  `T_kappa` ordering in CONTRACT; test-receipt and Stage3-path reconciliation.
- **Tests:** `11 passed in 2.60s`, exit 0, SHA
  `1701ad430daffd565eb355c407ed457626eab1f5a90773ea65d617001b4ed448`.
- **Not run:** Stage2, SID export, Stage3, Stage4, R2, training, rerun, tuning,
  threshold scan, Stage3 rerank or inference postprocess.
