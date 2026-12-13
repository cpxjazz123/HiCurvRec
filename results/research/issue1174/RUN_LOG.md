# Issue #1174 run log

- **Mode:** FROZEN.
- **Read:** issue #1174, v63 operator/contract/tests, issue1173 preflight, Stage3 final-test receipts.
- **Fixed:** independent `lamU=2.0` spectral bound; real `T63` movement test
  (`72` rows, `rel_norm=0.06066315648260001`); sign/degeneracy/tie tests;
  `T_kappa` ordering in CONTRACT; test-receipt and Stage3-path reconciliation.
- **Tests:** `11 passed in 6.15s`, exit 0, SHA
  `0409e4ff5639198583a3c943d0f78eaa7c06109ffc3994ba304dbc4c24073cc3`.
- **Not run:** Stage2, SID export, Stage3, Stage4, R2, training, rerun, tuning,
  threshold scan, Stage3 rerank or inference postprocess.
