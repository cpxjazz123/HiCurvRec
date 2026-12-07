## 任务定位（两段式工作流 — 发布归档包只读一致性验证，严禁启动 Stage2/3 训练）

#880（`RELEASE_MANIFEST_V23`，禁训）已完成并关闭（`4 passed`）：
- 确认纯净发布树含 **379 files / 6,510,070 bytes**，确定性树摘要 `release_tree_digest = b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b`。

本 Issue 为 **发布归档包只读一致性验证（禁训）**：在不启动任何训练、不改动任何既有代码树与 `issue855..880` 文件、不向仓库提交大二进制 `.tar.gz` 压缩包的前提下，于 `results/research/issue<编号>/` 提供确定性内存/流式 tar 归档打包与还原自检脚本 `verify_release_tarball.py`，确认 379 个文件可按规范权限/固定 mtime 确定性打包并 100% 还原匹配 `release_tree_digest`。

---

## 1. 任务清单（只读验证，无训练、不提交二进制归档）

1. **`verify_release_tarball.py` 与 `RELEASE_TARBALL_CHECK.json`**
   - 读取 `issue880 RELEASE_MANIFEST_V23.json`，在内存中构造确定性 tar 归档流（固定 `mtime=0`、归零 `uid/gid`、按字典序写入 379 个文件）；
   - 记录 tar 流总字节数与流 SHA-256（验证两次独立运行流 SHA-256 完全一致），并从内存 tar 流逐个提取比对 379 个文件的 SHA-256，确认重组计算的 `release_tree_digest == b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b`。
2. **`test_release_tarball.py`**
   - 校验内存 tar 流幂等性、379 文件还原零误差与不留大二进制归档在仓库内。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

