# Issue #873 RUN_LOG — paper figure rendering (no training)

- issue: #873 【图结构监督迭代】论文插图渲染归档(禁训):基于 PLOT_DATA_V23 生成四组出版级矢量/PNG 图表与图注
- issue body sha256: `6724dee8afcddd7587750fbabba7a316ee8728488644744dd0f26057edcb6dd9`
- locked repo SHA: `7b5ccbd56595588364d68eeefdd919b60874fdc9`
- INFRA_MODE: **FROZEN** — 原句 "所有产出仅写入 `results/research/issue<编号>/`"、"严禁修改任何既有
  `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`" 与 "不改动既有代码树与
  `issue855..872` 文件"。
- training: **NONE** — 原句 "绝对禁训"。
- 修改范围: 仅 `results/research/issue873/` 的渲染脚本、8 个图表、图注模板与测试;不重跑任何计算证据。

## Input (read-only)

- `results/research/issue872/PLOT_DATA_V23.json` (SHA-256 recorded in BUILD.log).

## Results

- 8 files: fig1-fig4 `.pdf` (13.7-17.8 KB) + `.png` (58-152 KB, 300 dpi).
- FIGURE_DATA.json: sha256 `a51a78da9f95d215696d65705e8384242e2b4e1d49e8ded0e40e69a5aa946fd3`.
- FIGURES_CAPTIONS.tex: four figure* environments, unique labels.
- PYTEST.log: 3 passed (magic/size, FIGURE_DATA == PLOT_DATA, caption numbers).
