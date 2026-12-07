## 任务定位（两段式工作流 — 全链反证附录合并归档，严禁启动 Stage2/3 训练）

#861（流形标定输入侧 `v26` 白盒诊断，禁训）已完成并关闭：
- 对五模体冻结 `curvdiff` 标定输入的白盒审计证明：**标定保真度高**（Spearman `0.956–0.981`、`log distortion ≤ 0.007`）、**无方差塌缩**（块方差 `0.47–0.99`、块有效秩 `5.4–8.0`）、`block_scales` 与 `q50` 失配不构成缺陷、`H1–H5` 全部 `REFUTED`。

至此，**上游标定输入侧（`#861`）、中游核构建/扩散算子层（`#849`）、下游 RQ-VAE 对齐侧（`#853`）** 全部三个层面均已完成定量证伪。本 Issue 为 **论文全链反证附录更新（禁训）**：在不修改任何既有候选树与 `issue855/857/858/859/860` 文件的前提下，于 `results/research/issue<编号>/` 生成包含完整上—中—下游三段式反证总表的更新版 LaTeX 表格与校验测试。

---

## 1. 任务清单（只读生成，无训练、不改候选树）

1. **`LATEX_COMPLETE_REFUTATIONS.tex`**
   - 合并 `#830`/`#834`/`#839`（核演化边界）、`#849`（中游算子层 `H1–H5`）、`#853`（下游对齐侧 `H1–H6`）与 `#861`（上游标定输入侧 `H1–H5` + 五模体 Spearman / log distortion / 块有效秩），生成统一的 `booktabs` 完整反证附录表。
2. **`COMPLETE_AUDIT_SUMMARY.json` 与只读 pytest**
   - 索引 `issue855`/`857`/`858`/`859`/`860`/`861` 的完整交付物列表与 SHA-256，解析 `LATEX_COMPLETE_REFUTATIONS.tex` 数值并与源 JSON 逐格比对校验（Zero rounding/transcription errors）。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/TIGER_2018_*` 候选树、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

