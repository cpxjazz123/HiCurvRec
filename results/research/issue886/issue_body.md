## 约束声明
- **严格禁训**：不启动任何 Stage1/2/3/4 训练或重放，不访问远程训练主机。
- **零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..885/` 下既有文件；所有新增脚本、日志与报告仅写入 `results/research/issue<new>/`。

## 背景与空白点
- `#883`（`AE_VERIFY_FINAL`）已验证 `issue855..882` 共 16 个只读套件（62/62 passed）；
- 随后 `#884`（`RELEASE_MANIFEST_V23_FINAL`，422 文件 / `6bc8d285…`）与 `#885`（`RELEASE_TARBALL_CHECK_FINAL`，422/422 确定性还原 / `84a39626…`）相继完成，尚缺将 `#883`、`#884`、`#885` 纳入统一终极总验并签发 `FINAL_CLOSURE_V23` 封版证书。

## 任务目标
1. 只读串联 `#883`（16 套件 62 tests）与 `#883` 自身单测（4 tests）、`#884`（5 tests）、`#885`（4 tests）共 **19 个只读套件**，验证全部通过（0 failed / 0 errors / 0 skipped）。
2. 核验执行前后 `issue875` PDF 哈希（`4c129a50…`）、`#884` 422 文件清单摘要（`6bc8d285…`）与 `#885` 归档流哈希（`84a39626…`）保持逐字节不变。
3. 产出 `FINAL_CLOSURE_V23.json`、`FINAL_CLOSURE_V23.md` 与 `VERDICT.md`，签发 `FINAL_CLOSURE_PASS = true`，并编写只读交叉核验单测。

## 验收标准
- 19 个只读套件全绿（0 failed / 0 skipped）；
- 新增 `pytest` 单测全部通过，确认 `issue855..885` 零篡改。
