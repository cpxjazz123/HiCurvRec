## 约束声明
- **严格禁训**：不启动任何 Stage1/2/3/4 训练或重放，不访问远程训练主机。
- **零侵入既有资产**：禁止修改任何已有模型代码及 `results/research/issue855..883/` 下既有文件；所有新增脚本、索引与测试报告仅写入 `results/research/issue<new>/`。

## 背景与空白点
- `#880`（`RELEASE_MANIFEST_V23`）已定稿截至 `issue879` 的 379 文件纯净发布清单；
- 随后 `#881`（`RELEASE_TARBALL_CHECK`）、`#882`（`FINAL_SIGNOFF_V23`）与 `#883`（`AE_VERIFY_FINAL`，16 套件 62/62 passed，`AE_FINAL_READY = true`）依次完成闭环，但 `issue880..883` 自身尚未被纳入统一的终版发布清单与顶层只读总索引。

## 任务目标
1. 只读扫描并扩展索引 `issue855..883` 全部发布文件（排除缓存与临时文件），计算确定性 SHA-256 与清单摘要，生成 `RELEASE_MANIFEST_V23_FINAL.json`。
2. 生成 `ARTIFACT_FINAL_INDEX.md`，统一指向 `#883`（`AE_VERIFY_FINAL`）、`#882`（`FINAL_SIGNOFF_V23`）、`#880`（`RELEASE_MANIFEST_V23`）与 `#878`（`README_V23_ARTIFACT`）及五模体 `K_geo v23` 终版 R2 指标（`graphwedge=428`, `graphm4=425`, `graphm3=431`, `graphrecip=432`, `graphffl=433`）。
3. 编写只读单元测试验证：
   - `#880` 原有 379 文件子集与摘要保持不变；
   - `issue880..883` 关键报告与测试全部在册且无绝对路径/密钥/IP 泄露；
   - `#883` `test_ae_verify_final.py` 保持全绿（4 passed）且 PDF 哈希不变。

## 验收标准
- 新增 `pytest` 只读测试全绿（0 failed / 0 skipped）；
- `results/research/issue<new>/` 产出 `RELEASE_MANIFEST_V23_FINAL.json`、`ARTIFACT_FINAL_INDEX.md` 与 `VERDICT.md`。
