## 任务定位（两段式工作流 — 全系列只读扩展总验，严禁启动 Stage2/3 训练）

#882（`FINAL_SIGNOFF_V23`，禁训）已完成并关闭（`FINAL_SIGNOFF_PASS = true`，`6 passed`）：
- 六大里程碑全部 `PASS` 并逐值校验（五模体全链、#855 共享算子、三段式 17/17 REFUTED + 12 历史诊断行、6 页图文 PDF、#877 AE 41/41、`CAMERA_READY` 250 文件 + 379 文件 tar 流 `DETERMINISTIC_MATCH`）。

本 Issue 为 **全系列 AE 扩展终验入口归档（禁训）**：在不启动任何训练、不改动任何既有代码树与 `issue855..882` 文件的前提下，于 `results/research/issue<编号>/` 提供扩展版只读总验入口 `ae_verify_final.py`，串联全部 `issue855..882`（含 `#877` 的 11 个基础套件与 `#878/#879/#880/#881/#882` 的 5 个发布校验套件，共 16 suites）并产出 `AE_VERIFY_FINAL_REPORT.{json,md}`。

---

## 1. 任务清单（只读串联，无训练、不改既有树）

1. **`ae_verify_final.py`**
   - 调用并运行 `issue877/ae_verify_all.py`（或等价运行全部 16 个只读套件：`issue855/857/858/863/865/868/869/872/873/875/876` + `issue878/879/880/881/882`）；
   - 在运行涉及重编译 PDF 的套件后保持受控文件快照一致性（幂等性不破坏 `issue876/880/881` 校验）。
2. **`AE_VERIFY_FINAL_REPORT.json`、`AE_VERIFY_FINAL_REPORT.md` 与 `test_ae_verify_final.py`**
   - 汇总全部 16 suites 的用例数、passed 数、0 failed/skipped、墙钟耗时及 `AE_FINAL_READY = true`；
   - 校验报告数字与 JUnit/日志逐项一致。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

