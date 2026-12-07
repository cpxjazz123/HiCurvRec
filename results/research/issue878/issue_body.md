## 任务定位（两段式工作流 — Artifact 顶层 README 归档，严禁启动 Stage2/3 训练）

#877（`AE_VERIFY_ALL`，禁训）已完成并关闭（`AE_READY = true`，11 suites / 41/41 passed，总墙钟 11.12 s）：
- 单入口 `ae_verify_all.py` 已完整串联 `issue855..876` 全部 11 个只读测试套件、重新核验 287 文件 / 3,028,086 bytes SHA-256，并在重编译 `issue875` PDF 后逐字节恢复快照保证幂等可复现（连续两次 `AE_READY = true`）。

本 Issue 为 **论文 Artifact 顶层 README 归档（禁训）**：在不启动任何训练、不改动任何既有代码树与 `issue855..877` 文件的前提下，于 `results/research/issue<编号>/` 生成面向审稿人与开源用户的单页导航文档 `README_V23_ARTIFACT.md` 及路径/数字自检测试。

---

## 1. 任务清单（只读生成，无训练、不改既有树）

1. **`README_V23_ARTIFACT.md`**（英文，清晰简洁）
   - **Quick Verification (1 command)**：`python results/research/issue877/ae_verify_all.py`（预期 `11 suites / 41 passed`，`AE_READY=true`）；
   - **Paper Materials Map**：指向 `issue875`（6 页图文 PDF 与 `.tex`）、`issue873`（4 组 PDF/PNG 插图）、`issue869`（27 行外部横向对比表）、`issue868`（60 条参照溯源）、`issue865`（开销与零推理参数表）、`issue863`（29 条全链反证）、`issue860`（复现指南）与 `issue876`（287 文件清单）；
   - **Five-Motif Frozen Arms & R2 Archive**：列出 5 个最终臂目录、Git SHA、Stage3 `hits@10`/`R@10` 及 R2 路径（`r2:genrec/{428,425,431,432,433}/`）。
2. **`test_readme_artifact.py`**
   - 校验文档中引用的全部仓库相对路径存在、SHA/数字与 `FINAL_AUDIT_INDEX.json` / `AE_VERIFY_REPORT.json` 一致。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

