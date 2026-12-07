# Issue #872 RUN_LOG — plot data package + executive summary (no training)

- issue: #872 【图结构监督迭代】论文绘图数据与执行摘要归档(禁训):生成五模体 K_geo v23 绘图数值包
  PLOT_DATA_V23 与 EXECUTIVE_SUMMARY
- issue body sha256: `8b3e07746d853e5ac8cf32de1c4e1f2d8b471d4dce5bef2f960d0067607d35a1`
- locked repo SHA: `4d683904faa224f6e01590f6d2720eaa6f300f80`
- INFRA_MODE: **FROZEN** — 原句 "所有产出仅写入 `results/research/issue<编号>/`"、"严禁修改任何既有
  `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`" 与 "不改动既有代码树与
  `issue855..870` 文件"。
- training: **NONE** — 原句 "绝对禁训"。
- 修改范围: 仅 `results/research/issue872/` 的抽取脚本、数据包、摘要与测试;不重跑任何计算证据。

## Inputs (read-only)

| input | role |
|---|---|
| `results/research/issue857/MAIN_TABLES.json` | Series A/B; v23 stage3, baseline, stage1, base_rq hits |
| `results/research/issue865/OVERHEAD_TABLE.json` | Series C benchmark timings |
| `results/research/issue868/REFERENCE_PROVENANCE_V23.json` | Series A base_rq R@10 |
| `results/research/issue869/BASELINE_COMPARISON_V23.json` | Series D v23 and 21 external arms |

## Results

- BUILD.log: series A/B/C = 5 rows each; D = 5 v23 + 21 external arms.
- PLOT_DATA_V23.json: sha256 `cf0d2b8bcf7f323bd07776533af2c91e835a17d7e27d40a716749cc555d0a1e4`.
- EXECUTIVE_SUMMARY_V23.md: CN+EN one-pager.
- PYTEST.log: 6 passed (source hashes, every A-D number, external ordering, summary headlines).
