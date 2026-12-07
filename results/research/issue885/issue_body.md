## 约束声明
- **严格禁训**：不启动任何 Stage1/2/3/4 训练或重放，不访问远程训练主机。
- **零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..884/` 下既有文件；所有新增脚本、报告与单测仅写入 `results/research/issue<new>/`，打包与还原测试必须在内存或临时目录内完成且不污染工作树。

## 背景与空白点
- `#881`（`RELEASE_TARBALL_CHECK`）仅对 `#880` 的 379 文件清单（截至 `issue879`）完成了确定性内存打包与还原校验；
- `#884`（`RELEASE_MANIFEST_V23_FINAL`）已将终版发布清单扩展至 **422 files / 6,718,682 bytes**（`final_release_tree_digest = 6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543`），覆盖 `issue855..883`，但尚缺对这 422 个文件的确定性打包与还原校验。

## 任务目标
1. 读取 `results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json`，按确定性排序、固定 mtime/uid/gid/mode 在内存中构建 `.tar.gz`（或 `.tar`）归档流。
2. 验证连续两次内存打包的归档字节流 SHA-256 完全一致（确定性可复现），且零绝对路径/缓存残留。
3. 在内存或隔离临时目录中完整解包还原全部 **422/422** 个文件，逐文件比对还原后的 SHA-256 与 `RELEASE_MANIFEST_V23_FINAL.json` 及工作树原始文件逐字节一致（含 `issue875` PDF 哈希 `4c129a50…`）。
4. 编写只读单元测试验证上述 422 文件确定性打包、完整还原及 `#884` 摘要一致性（0 failed / 0 skipped）。

## 验收标准
- 新增 `pytest` 只读测试全绿（0 failed / 0 skipped）；
- `results/research/issue<new>/` 产出 `RELEASE_TARBALL_CHECK_FINAL.json`、`REPORT.md` 与 `VERDICT.md`。
