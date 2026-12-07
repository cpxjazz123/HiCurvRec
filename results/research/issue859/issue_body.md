## 任务定位（两段式工作流 — 论文方法/实验定稿文本与最终审计总索引归档，严禁启动 Stage2/3 训练）

#858（LaTeX 附录渲染与数值校对，禁训）已完成并关闭：
- 基于 `#857 PAPER_PACKAGE_V23` 与 `#855 VERIFY_V23` 固化 JSON，交付 `LATEX_MAIN_TABLE.tex`、`LATEX_STAGE2_DIAGNOSTICS.tex`、`LATEX_REFUTATION_MATRIX.tex`、`LATEX_FORMULA_BLOCK.tex`，并通过 `test_latex.py`（`4 passed`）逐格数值校对。

本 Issue 为 **论文定稿文本与总索引归档（禁训）**：在不启动任何训练、不改动任何既有候选树与 `model/*.py` 的前提下，将 `issue855`（共享算子复验）、`issue857`（定稿数据包）与 `issue858`（LaTeX 表格）串联为一个可直接用于论文撰写与审稿自查的最终总索引包，写入 `results/research/issue<编号>/`。

---

## 1. 任务清单（只读生成，无训练、不改候选树）

1. **`PAPER_SECTION_DRAFT.md`（英文学术论文方法与实验章节草稿）**
   - Strictly grounded in `issue855`/`issue857`/`issue858` JSONs：撰写可直接用于论文的 Method（`K_geo v23` 统一纯流形核公式与三条约束）、Main Results（五模体完整对比分析）、Pareto & Alignment Analysis（`#830/#834/#839/#849/#853` 机制因果与边界）；所有数字严格引用固化 JSON，零杜撰。
2. **`FINAL_AUDIT_INDEX.json`（全系列终审总索引）**
   - 索引五模体最终臂、Git SHAs、target/SID/checkpoint SHAs、Stage4 审计编号、R2 路径、以及 `issue855`、`issue857`、`issue858` 全部收口交付物的 SHA-256，并通过只读 pytest 校验全部路径存在且 SHA-256 匹配。
3. **LaTeX 语法完整性静态校验**
   - 对 `#858` 的 4 个 `.tex` 文件做花括号匹配、`&` 列数一致性、`\toprule/\midrule/\bottomrule` 与 math mode 配对检查（`test_final_package.py`）。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/TIGER_2018_*` 候选树、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

