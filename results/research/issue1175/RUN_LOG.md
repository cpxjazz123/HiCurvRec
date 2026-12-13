# Issue #1175 run log

- **Mode:** FROZEN.
- **Read:** issue #1175, v63 preflight/tests, issue1174 receipts, TOOL_CHAINS.
- **Fixed:** separated `T_kappa` (`1,580`) and final `T63` (`72`,
  `rel_norm=0.06066315648260001`); synchronized log/copy SHA
  `0409e4ff...`; redirected `stage3_artifacts.final_test` to issue1170; added
  spectral-overflow `pytest.raises` test.
- **Tests:** `11 passed in 6.15s`, exit 0.
- **Not run:** Stage2, SID export, Stage3, Stage4, R2, training, rerun, tuning,
  threshold scan, Stage3 rerank or inference postprocess.
