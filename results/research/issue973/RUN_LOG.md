# Issue #973 RUN LOG

- issue: #973;body sha256 `2b069fa4257f2d720d3d31175aac2308148d7e4160f86c4e2d6d7e2df356b0f0`
- 基线 Git SHA:`c9c98da9cfc12fe126364cb8189dba35d2eaeb82`
- INFRA_MODE FROZEN;训练授权:3 次冻结基线单卡全链。

## 协议依据

历史 2,093 的 Stage2 `train_start` 记录 `world_size=1`、`batch_size_per_rank=4096`、
`total_batch_size=4096`;因此校准副本不改 batch/累积逻辑,只改 `ARM_NAME`(适配 diff 12 行)。

## 命令与日志

| 阶段 | 命令 | 日志 | 结果 |
|---|---|---|---|
| 复制与改名 | frozen → calib | `ADAPTER_DIFF.diff` | 仅 ARM 名 |
| Stage2 R1 | `stage2_start TIGER_2018_base_rq_singlecard_calib_rq` | `STAGE2_R1.log` | exit 0,SID `27659308…` |
| SID 准入 R1 | `sid_quality.py` | `SID_GATE_R1.log` | `allow=true`,collision 0.0824 |
| 守卫 R1 | `l1_guard_capacity.py` | `L1_GUARD_R1.json` | OK(`l1_norm=0.2109`) |
| Stage3 R1/R2/R3 | `stage3_start .../item_sids.json` | Stage3 原生 trace | 2,029 / 1,662 / 1,801 |
| Stage4 x3 | `stage4_audit --include-passing` | `STAGE4_AUDIT_R*.log` | 全部 PASS |
| R2 x3 | `upload_stage3.py` | `R2_UPLOAD_R*.log` | 486/487/488 |
| 汇总 | `build_calibration.py` | `CALIBRATION.json` | ref 2,029 / S 2,059 / span 367 |
