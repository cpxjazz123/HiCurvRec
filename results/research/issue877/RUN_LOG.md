# Issue #877 RUN_LOG — one-command AE verification (no training)

- issue: #877 【图结构监督迭代】论文 AE 一键只读验收入口归档(禁训):单入口串联 issue855..876 全部只读测试与
  SHA-256 校验(AE_VERIFY_ALL)
- issue body sha256: `27f8390646e161d3931bbdf8b3527bdb7b13b524490a573bbd13ec75fac8f042`
- locked repo SHA: `88030874d03f2cdf2a7b36a16ca51d83aeebc6e7`
- INFRA_MODE: **FROZEN** — 原句 "所有产出仅写入 `results/research/issue<编号>/`"、"严禁修改任何既有
  `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`" 与 "不改动既有代码树与
  `issue855..876` 文件"。
- training: **NONE** — 原句 "绝对禁训"。
- 修改范围: 仅 `results/research/issue877/` 的入口脚本、运行日志、报告与报告校验测试;不重跑任何计算证据
  (只跑既有只读测试)。

## Results

- First run exposed the non-deterministic regenerated PDF; the runner now snapshots/restores it after issue875.
- AE_VERIFY_REPORT.json: AE_READY=true, 11 suites, 41 tests, 41 passed, 0 failed/errors/skipped, 11.124 s.
- Idempotence: a second consecutive run is also AE_READY=true; PDF restored to `4c129a50…`.
- PYTEST.log (report self-check): 4 passed.
