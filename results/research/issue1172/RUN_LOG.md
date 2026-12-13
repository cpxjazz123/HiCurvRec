# Issue #1172 run log

- **Mode:** FROZEN.
- **Read:** issue #1172, `V63_GATE.md`, v62 review/reconciliation, v62 mechanism
  source, Phase-1/v62 targets and SIDs, `train.parquet`.
- **Measured:** 155 target rows moved; 5,586 L3 SID rows changed; 23,086/131,837
  (17.51%) Stage3 target events affected; 6,382 L3 token-histogram L1 distance;
  4,071/6,171 prefix cells changed L3 multiset.
- **Wrote:** `DIAGNOSIS.md`, `HYPOTHESES.json`, `CONTRACT.md`,
  `V63_HYPOTHESIS.md`, `LEAK_EVIDENCE.json`, `v63_operator.py`,
  `tests/test_v63_operator.py`.
- **Tested:** `11 passed` in `pytest_v63.txt`; exit 0.
- **Closure evidence:** Stage3 trainer SHA `80bf54f1...` and beam SHA
  `e4a788da...` match the archived v62 `test_final` binding.
- **Not run:** Stage2, SID export, Stage3, Stage4, R2, replay, rerun, tuning,
  threshold scan, Stage3 rerank/postprocess.
