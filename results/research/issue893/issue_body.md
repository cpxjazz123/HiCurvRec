## 约束声明
- **严格禁训**：不启动任何 Stage1/2/3/4 训练或重放，不访问远程训练主机。
- **零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..892/` 下既有文件；禁止向仓库写入二进制归档文件；所有新增脚本与报告仅写入 `results/research/issue<new>/`。

## 背景与空白点
- `#892`（`AE_IDEMPOTENCY_SEAL_V23`）在 `release_content_audit` 中实测发现：422 文件冻结发布语料内有 **4 个历史文件**共 **67 处**本地绝对路径字符串（`issue856/stage2_metrics.py` 1 处、`issue857/REPRODUCIBILITY_MANIFEST.json` 5 处、`issue866/stage2_metrics.py` 1 处、`issue868/REFERENCE_PROVENANCE_V23.json` 60 处），因禁止修改既有文件而尚未在对外导出层完成脱敏验证。

## 任务目标
1. 只读复跑 `results/research/issue892/test_idempotency_seal.py`（5 passed），确认提交后 `IDEMPOTENCY_SEAL_PASS = true`、PDF `4c129a50…`、422 清单 `6bc8d285…` 与原始归档流 `84a39626…` 不变。
2. 编写纯内存脱敏导出器，仅对上述 4 个文件在内存中将 67 处绝对路径规范化为相对路径/`<REPO_ROOT>` 占位符，其余 **418/422** 个成员保持逐字节不变，生成确定性脱敏内存 `tar.gz` 流（两次构建 SHA-256 完全一致）。
3. 对脱敏后的全部 422 个成员执行全量合规扫描，确认 **0 绝对路径命中 / 0 密钥命中 / 0 私网 IP 命中**，并在 `results/research/issue<new>/` 产出 `SANITIZED_RELEASE_EXPORT_V23.json`、`VERDICT.md` 与只读 `pytest` 单测。

## 验收标准
- 新增 `pytest` 只读测试全绿（0 failed / 0 skipped）；
- `issue855..892` 零篡改且脱敏后 422 成员全部合规零泄露。
