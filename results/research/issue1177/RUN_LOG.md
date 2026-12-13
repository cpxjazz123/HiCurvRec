# Issue #1177 run log

- **Mode:** FROZEN; only the issue-authorized `export_check.py` integration
  changed outside the candidate tree.
- **Copied:** Euclidean `TIGER_2018_graphrecip_k64_base_rq` to
  `TIGER_2018_graphrecip_v63_clcs_rq`; removed caches; changed `ARM_NAME`.
- **Added:** v63 operator/target/wiring/export and three test files.
- **Built:** target `T63` offline (`target_build.txt`, exit 0).
- **Tested:** focused `16 passed`, full candidate suite `80 passed`, exit 0 (`pytest_v63.txt`, `pytest_full.txt`).
- **Not run:** Stage2, SID export, Stage3, Stage4, R2, training, evaluation,
  rerank or postprocess.
