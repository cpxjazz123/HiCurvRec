## 任务定位（两段式工作流 — 论文附录 LaTeX 定稿与数值一致性校对，严禁启动 Stage2/3 训练）

#857（`PAPER_PACKAGE_V23`，禁训）已完成并关闭：
- 已交付 `MAIN_TABLES.md/.json`、`FORMULA_AND_REFUTATIONS.md`、`FORMULA_PARAMS.json`、`REPRODUCIBILITY_MANIFEST.json`，`all_paths_present=true`，且五臂目标/SID 哈希在当前 HEAD 全部复核一致。

本 Issue 为 **论文附录 LaTeX 渲染与全量数值一致性校对（禁训）**：基于 `results/research/issue857/` 与 `results/research/issue855/` 的固化 JSON 证据，在 `results/research/issue<编号>/` 生成可直接粘贴进 LaTeX 论文的 `booktabs` 表格与公式定稿文件，并通过全量自动校对测试确保表格数字与原始 JSON 零笔误。

---

## 1. 任务清单（只读生成，无训练、不改候选树）

1. **生成 LaTeX 论文表格与数学公式定稿文件**
   - `LATEX_MAIN_TABLE.tex`：五模体统一核 `K_geo v23` vs 冻结欧氏基线（含三 seed 均值）、Stage-1 参照、`base_rq`、`R2 163/123` 的完整 `booktabs` 表格（含 `hits@10`、`R@10`、`R@5`、`NDCG@10`、`Δhits`、`win/loss`、`L2|L1`、`L3|L2`）；
   - `LATEX_STAGE2_DIAGNOSTICS.tex`：五模体 Stage2 指标表（`l1_hard_er`、L1/L2/L3 collision、occupancy、P/N/C、C3 gate 状态、R2 目录与 Stage4 审计编号）；
   - `LATEX_REFUTATION_MATRIX.tex`：汇总 `#830` / `#834` / `#839` / `#849`（`H1–H5`）/ `#853`（`H1–H6`）定量反证表；
   - `LATEX_FORMULA_BLOCK.tex`：`K_geo v23` 完整数学公式与五模体流形参数表（`c`、`gain`、`alpha`、`w`、`gate`）。
2. **自动数值一致性校验（只读 pytest）**
   - 解析生成的 `.tex` 表格数值，与 `results/research/issue857/MAIN_TABLES.json`、`FORMULA_PARAMS.json`、`results/research/issue855/VERIFY_V23.json` 逐格比对，确认 100% 一致、零四舍五入或抄录误差。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/TIGER_2018_*` 候选树、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

