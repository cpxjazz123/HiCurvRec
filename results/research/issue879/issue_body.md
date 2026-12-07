## 任务定位（两段式工作流 — 投稿与 AE 合规终审，严禁启动 Stage2/3 训练）

#878（`README_V23_ARTIFACT`，禁训）已完成并关闭（`4 passed`）：
- 交付英文单页导航文档 `README_V23_ARTIFACT.md`，串联一键验收入口（`ae_verify_all.py`）、论文图文包与五模体 R2 索引。

本 Issue 为 **论文 Camera-Ready 路径与合规终审（禁训）**：在不启动任何训练、不改动任何既有代码树与 `issue855..878` 文件的前提下，对五模体最终代码树与 `issue855..878` 论文包做一次只读静态扫描，确认无宿主绝对路径泄露（`/home/`、`/root/`、`/Users/`、`C:\` 等）或硬编码主机名/密钥，产出 `CAMERA_READY_CHECKLIST_V23.{json,md}` 写入 `results/research/issue<编号>/`。

---

## 1. 任务清单（只读扫描，无训练、不改既有树）

1. **只读静态路径与合规扫描**
   - 扫描 `K_geo v23` 五模体最终代码树（`wedge v22`, `m4 v20`, `m3 v23`, `recip v23`, `ffl v23`）源码（`.py`）及 `issue855..878` 面向论文/AE 的核心交付文档（`.tex`, `.md`, `verify_reference.py`, `ae_verify_all.py`）：
     - 检查是否包含硬编码绝对路径（`/home/`, `/root/`, `/Users/`, `/mnt/`, `/tmp/` 等）、硬编码密钥/Token/IP；若历史账本 JSON（如 `test_final.json` 原始机器路径记录）中有绝对路径，单独分类记录为只读历史审计字段而非运行依赖；
     - 确认所有论文 `.tex`、`.pdf`、AE 脚本与 `train_rqvae.py` 均严格采用仓库相对路径。
2. **`CAMERA_READY_CHECKLIST_V23.json`、`CAMERA_READY_CHECKLIST_V23.md` 与 `test_camera_ready.py`**
   - 汇总静态扫描结果与 `AE_READY=true` 状态，通过只读 pytest 确认源码与论文面向文件零绝对路径依赖与零密钥泄露。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

