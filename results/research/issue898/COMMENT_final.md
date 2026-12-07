## #898 完成（K_geo v27 第二段全链，禁训约束解除后的单次正式运行）：Stage4 PASS，R2 438，R@10 = 0.102414（2,537）

**一次正式运行，无消融/调参/多种子；锁定 SHA `c564e27248`，五个机制文件与 `model/*.py` 零改动**
（仅新增 `target_identity.json` 侧车供 Stage4 目标声明）。

- **目标**：`graphwedge_geokernel_v27_coords.npz` `50f7af60…` / digest `982aabc0…`，valid 9913；
  核权 min 0.4164 / q50 1.0000 / max 1.6587 / mean 0.9549，enhanced=damped=50%。
- **Stage2**：`stage2_8edb83a8f09d46609a5b2c0009481ccd`，4 卡 world=4、per-rank 1024、global 4096、
  1000 epochs、seed 42；训练 49.6 s。SID SHA `8e2bd201…`；三层碰撞 0.9759 / 0.3635 / **0.03991**；
  占用 239/256/256；`l1_hard_er=20.3362`；P/N 逐层见 `STAGE2_METRICS.json`。
- **SID 准入**：`allow=true`（collision 0.03991 < 0.40；quant 0.122、rank 10.877 仅告警）。
- **Stage3**：洁净 MCP 4 卡 DDP，per-rank 1024/global 4096，150 epochs，seed 42，beam 20；
  **R@10 = 0.102414（2,537 / 24,772）**，R@5 = 0.081019，NDCG@10 = 0.075896；checkpoint `97de0c22…`；
  同轮 in-test trace `rank_mismatches=0`，predictions/trace/table/manifest/meta 齐全。
- **Stage4**：`verdict=PASS`、`archive_ready=true`、`issues=[]`。
- **R2**：`r2:genrec/438/`，51 文件；stage2_source / item_sids / rqvae_best / recall / decode_trace /
  decode_trace_table 六件套齐全。
- **对照**（同 24,772 行、按 `global_row` 配对）：+86 vs #501 2,451（gained 513 / lost 427）；
  +40 vs v22 2,497（453/413）；−74 vs #604 2,611（419/493）；−73 vs #579 2,610（421/494）；
  +444 vs base_rq 2,093（988/544）；−13 vs R2 163 2,550（447/460）；−29 vs R2 123 2,566（673/702）。
- **首失/条件/零命中**：L1 12,038 / L2 8,056 / L3 1,341 / full 800；L2|L1 0.367363、L3|L2 0.713339；
  零命中 L1 0.485952 / L2 0.811158 / L3 0.865291 / full 0.897586。

结论：v27 通过 test_R@10 > 0.065 门槛，并优于 #501 与 v22，但未超过 #604/#579 与 R2 123/163。
证据：`results/research/issue898/`（`STAGE2_METRICS`、`STAGE3_ANALYSIS`、`STAGE4_AUDIT`、`RESULTS.json`、`VERDICT.md`、`REPORT.md`）。
