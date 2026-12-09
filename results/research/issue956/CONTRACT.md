# Issue #956 CONTRACT — k=64 欧氏基线(3 次)+ graphrecip K_geo v36(单卡)

- issue: #956 `【图结构监督迭代】第二段：授权单卡运行 k=64 欧氏基线对照（3 次）+ graphrecip K_geo v36（锁定 SHA 332480fe3828，global 4096）`
- body sha256: `78cb9dbc8fd5e900f899f35bb5fe9c51855c401bb517552f030238bcbdc44df2` (len 2003)
- INFRA_MODE: **FROZEN**。本 Issue 只授权"跑实验"(单卡 Stage2/Stage3/Stage4/R2);未授权新增/修改研究 Infra。
  允许的产物:两个执行树(基线校准副本、锁定 v36 的运行目录)与证据文件;禁止改 `tools/`、`tools/research/` 启动与准入门槛。
- 锁定机制 SHA: `332480fe3828`(仅允许运行,不得改核心机制)。

## 验收清单(逐条抄录,机械可判)

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | Part A:k=64 欧氏基线单卡全链 ×3 | 3 次,同 seed 42,global 4096 | train.parquet/valid/test 2018 | `stage2_start`→`stage3_start`→`stage4_audit`→R2 |
| C2 | Part B:v36 单卡全链 ×1 | 1 次,锁定 SHA | 同上 | 同上 |
| C3 | SID 准入守卫 | `L1_norm>0.5` 或 `L1_unique<0.5K` → COLLAPSE | `item_sids.json` | `l1_guard_capacity.py` |
| C4 | Stage3 协议 | 150 epochs,beam 20,单卡,同轮 trace | test 24,772 行 | `stage3_start` |
| C5 | Stage4/R2 | 4 个 generation 全部 PASS + 上传 | Stage3 产物 | `stage4_audit`;`upload_stage3.py` |
| C6 | 配对报告与判定 | `baseline_ref_single(k64)`、`S_single(k64)` | 24,772 行 trace | 本目录 `PAIRED_ANALYSIS.json` |

## 判定规则(原文)

- 零缺陷 + 守卫 OK:`v36 ≥ S_single(k64)` → 达标;`baseline_ref ≤ v36 < S` → 部分提升;`v36 < baseline_ref` → 负结果。
- 守卫 COLLAPSE → 不计入机制判定。
- 单卡 `global=4096` 必须标注口径差异。

## 机制修改范围

- 无机制改动。v36 树只加 `target_identity.json`(Stage4 目标声明)与 `stage2_metrics/` 记录;base 树是强制 `g=0` 的执行副本。
- 可能变化的证据:四次 SID、四次 Stage3 recall、四次 Stage4/R2、配对分析。
