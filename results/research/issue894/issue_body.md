## 约束声明
- **严格禁训**：不启动任何 Stage1/2/3/4 训练或重放，不访问远程训练主机。
- **零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..893/` 下既有文件；禁止向仓库写入二进制归档文件；所有新增脚本与报告仅写入 `results/research/issue<new>/`。

## 背景与空白点
- `#893`（`SANITIZED_RELEASE_EXPORT_V23`）已生成确定性脱敏内存归档流（`f5ea7a72… / 2,522,069 B`），但 `issue893` 自身提交后尚缺只读复验，且尚缺针对该脱敏归档流的内存解包还原、418/422 原始哈希比对及 4 个脱敏成员（`issue856/857/866/868`）解包后语法与合规性的端到端还原校验。

## 任务目标
1. 只读复跑 `results/research/issue893/test_sanitized_release_export.py`（6 passed），确认提交后 `PDF 4c129a50…`、422 清单 `6bc8d285…`、原始归档流 `84a39626…` 与脱敏流 `f5ea7a72…` 保持不变。
2. 在内存中对脱敏归档流（`f5ea7a72…`）执行完整解包还原校验：验证全部 **422/422** 个成员解包成功，其中 **418/422** 个成员还原后的 SHA-256 与工作树原始文件逐字节相等，4 个脱敏成员解包后通过 `ast.parse`/`json.loads` 且绝对路径/密钥/私网 IP 命中均为 **0**。
3. 核验 `issue855..893` 前后全量文件快照 `changed_paths = []`，产出 `SANITIZED_TARBALL_RESTORE_V23.json`、`VERDICT.md` 与只读 `pytest` 单测（`SANITIZED_RESTORE_PASS = true`）。

## 验收标准
- 新增 `pytest` 只读测试全绿（0 failed / 0 skipped）；
- `issue855..893` 零篡改且 `SANITIZED_RESTORE_PASS = true`。
