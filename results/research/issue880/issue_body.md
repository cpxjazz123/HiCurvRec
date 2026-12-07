## 任务定位（两段式工作流 — 发布包索引定稿与校验，严禁启动 Stage2/3 训练）

#879（`CAMERA_READY_CHECKLIST_V23`，禁训）已完成并关闭（`CAMERA_READY`，`3 passed`）：
- 只读扫描 250 个 primary 文件（五模体源码 104、`.tex` 12、`.md` 132、AE 脚本 2）：**0 绝对路径、0 密钥、0 硬编码 IP**。

本 Issue 为 **论文与 AE 发布清单定稿（禁训）**：在不启动任何训练、不改动任何既有代码树与 `issue855..879` 文件的前提下，于 `results/research/issue<编号>/` 生成过滤 `.pytest_cache` / `__pycache__` / 构建中间文件后的纯净发布包清单 `RELEASE_MANIFEST_V23.json` 与 `RELEASE_MANIFEST_V23.md`，并计算发布树的确定性 Merkle/汇总 SHA-256。

---

## 1. 任务清单（只读生成，无训练、不改既有树）

1. **`RELEASE_MANIFEST_V23.json` 与 `RELEASE_MANIFEST_V23.md`**
   - 汇聚五模体最终代码树（排除 `__pycache__`/`.pytest_cache`）与 `issue855..879` 面向论文/AE 发布的核心文件（`.py`, `.tex`, `.pdf`, `.png`, `.md`, `.json`），排除辅助编译中间文件（`.aux`, `.log`, `.out`）与缓存目录；
   - 按字典序排列路径并计算每个文件的 SHA-256、字节数及整棵发布清单的确定性汇总 SHA-256（`release_tree_digest`）。
2. **`test_release_manifest.py`**
   - 校验零缓存/零临时文件混入、所有文件存在且哈希精确匹配、且两次独立构建给出完全一致的 `release_tree_digest`。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

