## 任务定位（两段式工作流 — 论文插图渲染与一致性校验，严禁启动 Stage2/3 训练）

#872（`PLOT_DATA_V23` + `EXECUTIVE_SUMMARY_V23`，禁训）已完成并关闭（`6 passed`）：
- 已从 `issue857/865/868/869` 固化 JSON 只读抽取四组数据系列（Series A–D）并生成 `PLOT_DATA_V23.json` 与 `EXECUTIVE_SUMMARY_V23.md`。

本 Issue 为 **论文插图渲染归档（禁训）**：在不启动任何训练、不改动任何既有代码树与 `issue855..872` 文件的前提下，基于 `results/research/issue872/PLOT_DATA_V23.json` 在 `results/research/issue<编号>/` 生成 4 张可直接嵌入论文的高清 PDF/PNG 插图及 LaTeX `\begin{figure}` 图注模板，并校验插图数据与源文件一致。

---

## 1. 任务清单（只读渲染，无训练、不改既有树）

1. **渲染四组出版级论文插图（每张同时输出 `.pdf` 矢量图与 `.png` 300-dpi 预览图）**
   - `fig1_motif_gains.{pdf,png}`（Series A）：五模体 `K_geo v23` vs 冻结欧氏基线 vs Stage-1 vs `base_rq` 的 `hits@10` 分组柱状图（标注相对基线净增益 `+Δhits`）；
   - `fig2_level_breakdown.{pdf,png}`（Series B）：五模体条件命中率 `L2|L1` vs `L3|L2` 与首失分布（L1/L2/L3/full）堆叠/对比图；
   - `fig3_overhead_vs_gain.{pdf,png}`（Series C）：离线构建总耗时（s）vs 相对基线 `hits@10` 增益散点/双轴图（标注零推理参数 `0 extra params`）；
   - `fig4_external_ranking.{pdf,png}`（Series D）：`K_geo v23` 五模体（均值 `2,372.80`、最佳 `2,497`）vs `base_rq`（`2,093`）vs 21 个已完结外部复现臂（均值 `1,940.24`）的横向排序对比图。
2. **生成 `FIGURES_CAPTIONS.tex` 与 `test_figures.py`**
   - 产出四张图的 LaTeX `figure` 环境与图注代码；
   - `test_figures.py` 校验 8 个图文件存在非空、PDF 魔数 `%PDF-` / PNG 魔数合法、图注中引用的核心数字与 `PLOT_DATA_V23.json` 逐项一致。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

