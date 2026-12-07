## 任务定位（两段式工作流 — Artifact Evaluation 一键只读验收入口归档，严禁启动 Stage2/3 训练）

#876（`ARTIFACT_CHECKLIST_V23`，禁训）已完成并关闭（`4 passed`）：
- 登记并验证了 15 个组件 / **287 个文件** / 3,028,086 bytes 的完整 SHA-256 清单。

本 Issue 为 **论文 AE 一键只读验收入口归档（禁训）**：在不启动任何训练、不改动任何既有代码树与 `issue855..876` 文件的前提下，于 `results/research/issue<编号>/` 提供单一入口脚本 `ae_verify_all.py` 与汇总报告 `AE_VERIFY_REPORT.{json,md}`，使外部审稿人/AE 评审只需一条命令即可只读复验全部核构建、模型零 diff、LaTeX 编译、插图与 287 个文件 SHA-256。

---

## 1. 任务清单（只读串联，无训练、不改既有树）

1. **`ae_verify_all.py`**
   - 依次在只读模式（`pytest -q` 或子进程）运行已有的核心只读验证套件（覆盖 `issue855/test_verify_v23.py`、`issue857/test_package.py`、`issue858/test_latex.py`、`issue863/test_complete_refutations.py`、`issue865/test_overhead.py`、`issue868/test_reference_provenance.py`、`issue869/test_baseline_comparison.py`、`issue872/test_plot_data.py`、`issue873/test_figures.py`、`issue875/test_paper_with_figures.py`、`issue876/test_artifact_checklist.py`），收集每项通过数与耗时；
   - 确认 0 failed、0 skipped。
2. **`AE_VERIFY_REPORT.json` 与 `AE_VERIFY_REPORT.md`**
   - 记录总测试套件数、总 passed 用例数、总耗时及最终 `AE_READY = true` 判定。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

