# Issue #875 RUN_LOG — paper with figures (no training)

- issue: #875 【图结构监督迭代】论文图文终版汇编(禁训):将 FIGURES_V23 四张矢量插图并入论文正文编译生成
  PAPER_EXPERIMENTS_WITH_FIGURES
- issue body sha256: `ed4b0d7c99d0c759af7cec5642a2ab155c797b3e289d0abf06c87159862b660f`
- locked repo SHA: `5d67e95cdefb51c67397e21e74c4af80a1028d37`
- INFRA_MODE: **FROZEN** — 原句 "所有产出仅写入 `results/research/issue<编号>/`"、"严禁修改任何既有
  `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`" 与 "不改动既有代码树与
  `issue855..873` 文件"。
- training: **NONE** — 原句 "绝对禁训"。
- 修改范围: 仅 `results/research/issue875/` 的汇编脚本、图文文档与测试;不重跑任何计算证据。

## Inputs (read-only)

- `results/research/issue870/PAPER_EXPERIMENTS_COMPLETE.tex`
- `results/research/issue873/fig1_motif_gains.pdf` ... `fig4_external_ranking.pdf`
- `results/research/issue873/FIGURES_CAPTIONS.tex`

## Results

- PAPER_EXPERIMENTS_WITH_FIGURES.tex: sha256 `6196e0bb5640b79e4dd55fda7924fe803897401d935f345a98e3d6e97a9c508d`.
- COMPILE.log: two passes exit 0; 6 pages, 399,909 bytes; 0 undefined references; no missing figures.
- PYTEST.log: 5 passed (six sources, four figures, label/ref, balance, compile).
