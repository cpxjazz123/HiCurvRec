## #901 完成（K_geo v28 第二段全链）：Stage4 PASS，R2 440，R@10 = 0.103867（2,573）

**一次正式运行，无消融/调参/多种子；锁定 SHA `7e5d0decac`，五个机制文件与 `model/*.py` 零改动**
（仅新增 `target_identity.json` 侧车供 Stage4 目标声明）。

- **目标**：`graphwedge_geokernel_v28_coords.npz` `c5554e3c…` / digest `0cfb39ae…`，valid 9913；
  核权 min 0.4183 / q50 1.0000 / max 1.7062 / mean 0.9510，enhanced=damped=50%。
- **Stage2**：`stage2_fb57b8ab69d54f9ba8868dd12d80a7ff`，4 卡 world=4、per-rank 1024、global 4096、
  1000 epochs、seed 42；训练 51.1 s。SID SHA `844b2b3a…`；三层碰撞 0.9752 / 0.3581 / **0.036686**；
  占用 246/254/256；`l1_hard_er=20.5609`；P/N 逐层见 `STAGE2_METRICS.json`。
- **SID 准入**：`allow=true`（collision 0.036686 < 0.40；quant 0.1253、rank 10.868 仅告警）。
- **Stage3**：洁净 MCP 4 卡 DDP，per-rank 1024/global 4096，150 epochs，seed 42，beam 20；
  **R@10 = 0.103867（2,573 / 24,772）**，R@5 = 0.081826，NDCG@10 = 0.076143；checkpoint `68a1eb21…`；
  同轮 in-test trace `rank_mismatches=0`，predictions/trace/table/manifest/meta 齐全。
- **Stage4**：`verdict=PASS`、`archive_ready=true`、`issues=[]`。
- **R2**：`r2:genrec/440/`，52 文件；stage2_source / item_sids / rqvae_best / recall / decode_trace /
  decode_trace_table 六件套齐全。
- **对照**（同 24,772 行、按 `global_row` 配对）：+122 vs #501 2,451（gained 543 / lost 421）；
  +76 vs v22 2,497（465/389）；+36 vs v27 2,537（438/402）；−38 vs #604 2,611（409/447）；
  −37 vs #579 2,610（431/468）；+480 vs base_rq 2,093（1,018/538）；+23 vs R2 163 2,550（463/440）；
  +7 vs R2 123 2,566（687/680）。
- **首失/条件/零命中**：L1 11,795 / L2 8,270 / L3 1,333 / full 801；L2|L1 0.362719、L3|L2 0.716805；
  零命中 L1 0.476142 / L2 0.809987 / L3 0.863798 / full 0.896133。

结论：v28 通过 test_R@10 > 0.065 门槛，较 v27 +36；首次超过 R2 123/163，但仍低于 #604/#579 38/37 hits。
证据：`results/research/issue901/`（`STAGE2_METRICS`、`STAGE3_ANALYSIS`、`STAGE4_AUDIT`、`RESULTS.json`、`VERDICT.md`、`REPORT.md`）。
