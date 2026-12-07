## 任务定位（两段式工作流 — Artifact Evaluation 总检清单归档，严禁启动 Stage2/3 训练）

#875（`PAPER_EXPERIMENTS_WITH_FIGURES`，禁训）已完成并关闭（`5 passed`）：
- 将 `issue873` 的 4 张 `.pdf` 矢量插图与 6 份源表汇编编译为 **6 页 PDF**（399,909 bytes，0 undefined reference）。

本 Issue 为 **论文 Artifact 总检清单归档（禁训）**：在不启动任何训练、不改动任何既有代码树与 `issue855..875` 文件的前提下，于 `results/research/issue<编号>/` 生成面向审稿人与 Artifact Evaluation（AE）的单一总检清单 `ARTIFACT_CHECKLIST_V23.json` 与 `ARTIFACT_CHECKLIST_V23.md`，核验全套科研产物无死链、无缺失、SHA-256 全部闭环。

---

## 1. 任务清单（只读总检，无训练、不改既有树）

1. **`ARTIFACT_CHECKLIST_V23.json` 与 `ARTIFACT_CHECKLIST_V23.md`**
   - 汇总 `K_geo v23` 五模体最终代码树（`wedge v22`, `m4 v20`, `m3 v23`, `recip v23`, `ffl v23`）、`issue855`（共享算子复验）、`issue857`（定稿数据包）、`issue858`（LaTeX 四表）、`issue859`（论文章节草稿）、`issue860`（复现指南）、`issue861`/`issue863`（三段式 29 条反证与标定表）、`issue865`（开销与零推理参数表）、`issue868`（60 条参照溯源）、`issue869`（27 行外部横向对比表）、`issue872`/`issue873`（绘图数据与 8 张图表）及 `issue875`（6 页图文完整 PDF 与 `.tex`）的完整清单、路径、字节数与 SHA-256。
2. **`test_artifact_checklist.py`**
   - 逐项核验清单中所有文件路径在当前 HEAD 真实存在、非空且 SHA-256 精确匹配。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

