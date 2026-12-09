# Issue #964 RUN LOG

- issue: #964;body sha256 `9f24498865ef617077f72f4ba01608e5c4e1deac166be53347a527511a6f91c7`
- 锁定 SHA:`24b1703a33ee`;INFRA_MODE FROZEN。
- 需要训练(Stage2+Stage3 各一次),单卡 global 4096。

## 命令与日志

| 阶段 | 命令 | 日志 | 结果 |
|---|---|---|---|
| 锁定校验 | `git diff 24b1703a33ee -- <tree>` | 无差异 | 通过 |
| 累积 plumbing | trainer + 累积测试 | `ADAPTER_DIFF.diff` | 仅 plumbing |
| target 校验 | identity sha | `PYTEST_FULL.log` | `f118c226…` 匹配 |
| 全量测试 | `pytest <tree>/tests` | `PYTEST_FULL.log` | 58 passed |
| Stage2 | `stage2_start TIGER_2018_graphffl_geokernel_v37_rq` | `STAGE2_V37.log` | exit 0 |
| SID 准入 | `sid_quality.py` | `SID_GATE.log` | `allow=true`,collision `0.02832` |
| 容量守卫 | `l1_guard_capacity.py` | `L1_GUARD_V37.json` | OK |
| Stage3 | `stage3_start .../item_sids.json` | Stage3 原生 trace | `Dec-09-2026_14-18-40`,1,855 hits |
| Stage4 | `stage4_audit --include-passing` | `STAGE4_AUDIT.log` | PASS,`archive_ready=true` |
| R2 | `upload_stage3.py` | `R2_UPLOAD.log` | `r2:genrec/482/` |
| 配对 | `analyze_stage3.py` | `PAIRED_ANALYSIS.json` | NEGATIVE(-194 vs ref) |
