## 任务定位（两段式工作流 — 论文绘图数据与执行摘要归档，严禁启动 Stage2/3 训练）

#870（`PAPER_EXPERIMENTS_COMPLETE`，禁训）已完成并关闭（`4 passed`，6 份源表逐字汇编，两遍 `pdflatex` 编译 exit 0 输出 5 页 PDF，0 undefined reference）。

本 Issue 为 **论文绘图数据与执行摘要归档（禁训）**：在不启动任何训练、不改动既有代码树与 `issue855..870` 文件的前提下，基于已固化的 JSON 证据于 `results/research/issue<编号>/` 生成可直接用于论文插图绘制的结构化数据集 `PLOT_DATA_V23.json`、一页式中文/英文执行摘要 `EXECUTIVE_SUMMARY_V23.md` 及其一致性校验脚本。

---

## 1. 任务清单（只读抽取，无训练、不改既有树）

1. **`PLOT_DATA_V23.json`**
   - 从 `issue857 MAIN_TABLES.json`、`issue865 OVERHEAD_TABLE.json`、`issue868 REFERENCE_PROVENANCE_V23.json` 与 `issue869 BASELINE_COMPARISON_V23.json` 只读抽取四组可直接绘图的数据系列：
     - Series A：五模体 `K_geo v23` vs 冻结欧氏基线 vs Stage-1 vs `base_rq` 的 `hits@10` / `R@10` / `NDCG@10` 柱状图数据；
     - Series B：五模体分层条件命中率（`L2|L1` vs `L3|L2`）与首失分布（L1/L2/L3/full）对比数据；
     - Series C：离线核构建耗时（`kernel` + `SVD`）vs `hits@10` 增益散点数据；
     - Series D：`K_geo v23`（5 模体均值 `2,372.80` / 最佳 `2,497`）vs `base_rq`（`2,093`）vs 已完结 21 个外部方法复现臂的分布排序数据。
2. **`EXECUTIVE_SUMMARY_V23.md` 与 `test_plot_data.py`**
   - 生成简洁的一页式执行摘要；通过只读 pytest 校验 `PLOT_DATA_V23.json` 中每一个数值与源 JSON 100% 匹配（零笔误）。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

