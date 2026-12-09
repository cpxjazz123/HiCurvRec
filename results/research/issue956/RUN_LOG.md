# Issue #956 RUN LOG

- issue: #956,title `【图结构监督迭代】第二段:授权单卡运行 k=64 欧氏基线对照(3 次)+ graphrecip K_geo v36(锁定 SHA 332480fe3828,global 4096)`
- issue body sha256: `78cb9dbc8fd5e900f899f35bb5fe9c51855c401bb517552f030238bcbdc44df2`
- INFRA_MODE: **FROZEN**;未改 `tools/`、`tools/research/`、`stage3_T5Train/` 的生产代码。
- 机制代码:锁定 `332480fe3828`(v36);base 树是 v36 的强制 `g=0` 执行副本。

## 判定依据

Issue 明确要求训练(Part A 3 次 + Part B 1 次),因此本轮需要训练;预算为 4 条单卡全链。
实际墙钟约 2 h 45 min(超出技能建议的 100 min 预算,原因:4 条 Stage3 各约 28 min + 4 次 Stage2),
此处如实记录,不做时间伪造。

## 命令与日志

| 阶段 | 命令 | 日志 | 结果 |
|---|---|---|---|
| base target | `python3.9 scripts/build_target_k64_base.py` | `BUILD_BASE_TARGET.log` | sha `e0bb9189…`,digest `49c1d01c…` |
| base tests | `pytest <base>/tests` | 终端记录 | 64 passed |
| base R1/2/3 Stage2 | `stage2_start TIGER_2018_graphrecip_k64_base_rq` | `STAGE2_BASE_R*.log` | completed, exit 0 |
| base R1/2/3 Stage3 | `stage3_start results/stage2_RQ-VAE/.../item_sids.json` | Stage3 原生日志 | 2,225 / 2,194 / 2,164 |
| v36 Stage2 | `stage2_start TIGER_2018_graphrecip_geokernel_v36_rq` | `STAGE2_V36.log` | completed, exit 0 |
| v36 Stage3 | `stage3_start .../v36_rq/item_sids.json` | Stage3 原生日志 | 1,931 |
| 守卫 ×4 | `l1_guard_capacity.py` | `L1_GUARD_*.json` | 全部 OK |
| Stage4 ×4 | `stage4_audit --include-passing` | `STAGE4_AUDIT_*.log` | 全部 PASS |
| R2 ×4 | `upload_stage3.py` | `R2_UPLOAD_*.log` | 473/474/475/476 |
| 配对 | `analyze_stage3.py` | `PAIRED_ANALYSIS.json` | 见 REPORT |

## 机制修改范围

仅新增 `target_identity.json`(Stage4 目标声明)与 `stage2_metrics/`;核心机制 `/model/*.py`、
核公式、训练常数未改。
