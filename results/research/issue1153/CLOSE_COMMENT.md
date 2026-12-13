Issue #1153 closed with **INVALID_PREFIX_FREEZE__NEGATIVE_FULL**.

Stage2: `stage2_87a13b832eca4cce953802efa8f08898`, 1000 epochs, single card,
world_size=1, batch 4096, exit 0; SID `dc17d011...`; checkpoint `8ab810a6...`;
binding `0bd95d56...`; collapse min 0.911995 / last 0.914736 (no COLLAPSE).

L1 freeze audit: trainer table `cadd88de...` = Phase-1 L1 on 9,922/9,922;
generic checkpoint export rewrote the final table to 8,865/9,922 L1
(`original_differing_items=1,057`). Stage3 read the final table, so the
prefix-frozen claim is invalid.

Stage3: 150/150 epochs, COUNT_ONLY, single card; test_final
`24c81521...`; R@10 0.080010; hits@10 **1,982** (Phase 1 2,136, S_single 2,166,
Δ -154 / -184); L1 **10,791** (Δ -813); L2|L1 0.291261; L3|L2 0.792237.
Full is below Phase 1, so the Stage-2 curvature channel is closed. No Stage4,
R2, replay, rerank, or repeated seed.

Evidence: `results/research/issue1153/` (`REPORT.md`, `VERDICT.md`,
`FINAL_VERDICT.json`, `L1_FREEZE_AUDIT.json`, raw `test_final.json`/`HG_Rec.log`).
