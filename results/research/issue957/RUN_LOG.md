# Issue #957 RUN LOG

- issue: #957,`【图结构监督迭代】基线校准:graphffl 冻结欧氏基线单卡 global 4096 全链重跑 3 次,建立单卡参照`
- body sha256: `daa076a11e9db957f29ec7d10cd7b4ae494ee1878ac46de4e83f62c4e3ef59a3`
- INFRA_MODE: **FROZEN**;未改机制/输入/target/研究 Infra。

## 判定依据

Issue 明确要求 3 次单卡全链重跑,因此本轮需要训练;三条 Stage3 各约 28 min,总墙钟约 2 h。

## 命令与日志

| 阶段 | 命令 | 日志 | 结果 |
|---|---|---|---|
| 基线核对 | sha256 frozen tree + target | `BASELINE_SHA256SUMS.txt` | target `35653c73…` 匹配 |
| 适配 | 复制冻结树 + 累积 plumbing | `ADAPTER_DIFF.diff` | 只改 trainer + 1 测试 |
| 测试 | `pytest <calib>/tests` | `PYTEST_FULL.log` | 39 passed |
| R1/R2/R3 Stage2 | `stage2_start TIGER_2018_graphffl_singlecard_calib_rq` | `STAGE2_R*.log` | exit 0 |
| R1/R2/R3 Stage3 | `stage3_start .../item_sids.json` | Stage3 原生 trace | 2,049 / 1,925 / 1,766 |
| 守卫 ×3 | `l1_guard_capacity.py` | `L1_GUARD_R*.json` | 全部 OK |
| Stage4 ×3 | `stage4_audit --include-passing` | `STAGE4_AUDIT_R*.log` | 全部 PASS |
| R2 ×3 | `upload_stage3.py` | `R2_UPLOAD_R*.log` | 477/478/480 |
| 汇总 | `build_calibration.py` | `CALIBRATION.json` | ref 2,049 / S 2,079 |

## 失败与恢复

- 第一次 Stage2 派发(dispatch `stage2_d4b1c3712fb5433da1980add29463209`)在 epoch 801 因客户端
  `wait` 被中断而连坐终止,状态 `exited_incomplete`,无 SID/checkpoint,不进入任何证据链;
  重新派发三次完整运行即 R1/R2/R3。
