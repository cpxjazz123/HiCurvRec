# Issue #968 RUN LOG

- issue: #968;body sha256 `04309a70595fa90145858a228ae0b60be9a2c5f5050e9f0d9e62667109781fd3`
- 锁定 SHA:`da6e3f5c93dd`;INFRA_MODE FROZEN。
- 需要训练(Stage2+Stage3 各一次),单卡 global 4096。

## 命令与日志

| 阶段 | 命令 | 日志 | 结果 |
|---|---|---|---|
| 锁定校验 | `git diff da6e3f5c93dd -- <tree>` | 无差异 | 通过 |
| 累积 plumbing | trainer + 累积测试 | `ADAPTER_DIFF.diff` | 仅 plumbing |
| 全量测试 | `pytest <tree>/tests` | `PYTEST_FULL.log` | 65 passed |
| Stage2 | `stage2_start TIGER_2018_graphffl_geokernel_v38_rq` | `STAGE2_V38.log` | exit 0,occupancy 255/255/256 |
| SID 准入 | `sid_quality.py` | `SID_GATE.log` | `allow=true`,collision 0.02469 |
| 容量守卫 | `l1_guard_capacity.py` | `L1_GUARD_V38.json` | OK(`l1_norm=0.003906`) |
| Stage3 | `stage3_start .../item_sids.json` | Stage3 原生 trace | `Dec-09-2026_15-21-52`,1,829 hits |
| Stage4 | `stage4_audit --include-passing` | `STAGE4_AUDIT.log` | PASS,`archive_ready=true` |
| R2 | `upload_stage3.py` | `R2_UPLOAD.log` | `r2:genrec/484/` |
| 配对 | `analyze_stage3.py` | `PAIRED_ANALYSIS.json` | NEGATIVE(-26 vs v37,-220 vs R1) |

## 修正记录

- `tests/test_l1_guard_capacity.py` 原先用"熵 < 0.5"解释守卫;仓库规范是容量归一化碰撞
  `L1_norm=(collision-floor)/(K/N)`,`>0.5` 才 COLLAPSE。已改为规范定义(训练无关)。
