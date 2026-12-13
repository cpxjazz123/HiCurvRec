# Issue #1153 run log

- 2026-12-13: issue inspected; locked tree actual run snapshot is
  `bdd0299653` (logging-only fix over `8b17b75e5d`).
- Stage2 `stage2_start` run `stage2_87a13b832eca4cce953802efa8f08898`
  completed 1000 epochs, exit 0; SID SHA `dc17d011...`; collapse min 0.911995.
- Stage2 archive binding `0bd95d56...`; layer record
  `dc17d011...json`.
- Stage3 started with SID path; COUNT_ONLY=1; single card; 150 epochs.
- Stage3 finished; test_final SHA `24c81521...`; hits@10 1,982 (Phase 1 2,136;
  S_single 2,166); L1 10,791; L2|L1 0.291261; L3|L2 0.792237.
- L1 freeze audit: trainer table 9,922/9,922 vs Phase 1; final export
  8,865/9,922; export rewrote 1,057 items.
- Verdict: INVALID_PREFIX_FREEZE__NEGATIVE_FULL.
- No replay, Stage4, R2, Stage3 rerank, or tuning.
