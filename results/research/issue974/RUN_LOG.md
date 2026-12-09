# Issue #974 RUN LOG

- issue: #974;body sha256 `33343493bf61d52b27b3582a9f792293c21beae685d4b0e1c245a713e0f5c202`
- 锁定 SHA:`4ecb8f194cc2`;INFRA_MODE FROZEN。
- 需要训练一次(Stage2+Stage3),单卡 global 4096。

## 命令与日志

| 阶段 | 命令 | 日志 | 结果 |
|---|---|---|---|
| 锁定校验 | `git diff 4ecb8f194cc2 -- <tree>` | 无差异 | 通过 |
| 累积 plumbing | trainer + 累积测试 | `ADAPTER_DIFF.diff` | 仅 plumbing |
| 全量测试 | `pytest <tree>/tests` | `PYTEST_FULL.log` | 55 passed |
| Stage2 | `stage2_start TIGER_2018_graphffl_geokernel_v40_rq` | `STAGE2_V40.log` | exit 0 |
| SID 准入 | `sid_quality.py` | `SID_GATE.log` | `allow=true`,无告警,collision 0.08264 |
| 容量守卫 | `l1_guard_capacity.py` | `L1_GUARD_V40.json` | OK(`l1_norm=0.078125`) |
| Stage3 | `stage3_start .../item_sids.json` | Stage3 原生 trace | `Dec-09-2026_18-24-31`,1,782 hits |
| Stage4 | `stage4_audit --include-passing` | `STAGE4_AUDIT.log` | PASS,`archive_ready=true` |
| R2 | `upload_stage3.py` | `R2_UPLOAD.log` | `r2:genrec/489/` |
| 配对 | `analyze_stage3.py` | `PAIRED_ANALYSIS.json` | NEGATIVE |
