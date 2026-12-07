## 任务定位（两段式工作流 — 论文外部参照精确溯源归档，严禁启动 Stage2/3 训练）

#867（`APPENDIX_BUNDLE_V23_FINAL`，禁训）已完成并关闭（`4 passed`，`pdflatex` 两遍编译 exit 0 输出 4 页，6 个 `booktabs` 表无悬空引用）。

本 Issue 为 **论文外部参照精确溯源归档（禁训）**：在不启动任何训练、不改动既有代码树与 `issue855..867` 文件的前提下，为论文主表与正文中引用的全部对比参照建立一份逐项可追溯至仓库原始日志/账本的 `REFERENCE_PROVENANCE_V23.json` 与 `REFERENCE_PROVENANCE_V23.md`，写入 `results/research/issue<编号>/`。

---

## 1. 溯源任务清单（只读核查，无训练、不改候选树）

1. **提取并交叉核验所有外部/历史参照数字的原始仓库证据**
   - 五模体冻结欧氏基线：`#501`（`graphwedge 2,451`）、`#495`（`graphm4 2,306`）、`#653`（`graphm3` 3 seeds `2367/2237/2300` 均值 `2,301.33`）、`#719`（`graphrecip` 3 seeds `2104/2227/2372` 均值 `2,234.33`）、`#700`（`graphffl` 3 seeds `2307/2206/2324` 均值 `2,279.00`）；
   - Stage-1 参照：`#604`（`2,611`）、`#579`（`wedge 2,610` / `m3 2,366`）、`#663`（`m4 2,404`）、`#729`（`recip 2,282`）、`#683`（`ffl 2,321`）；
   - 历史单核参照：`v11 #786`（`wedge 2,569`）、`v7 #763`（`m3 2,377`）、`v18 #818`（`recip 2,313`）、`v9 #774`（`ffl 2,437`）；
   - 共享参照：`base_rq`（`2,093`）、`R2 163`（`2,550`）、`R2 123`（`2,566`）。
2. **产出 `REFERENCE_PROVENANCE_V23.json`、`REFERENCE_PROVENANCE_V23.md` 与 `test_reference_provenance.py`**
   - 逐条记录每个参照的来源 Issue/文件/R2 编号/SID SHA/Stage3 `test_final.json` 路径及实测 `hits@10`/`R@10`，并通过只读 pytest 与 `issue857 MAIN_TABLES.json` 核对 100% 一致。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/TIGER_2018_*` 候选树、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

