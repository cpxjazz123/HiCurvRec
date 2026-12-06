## #719 完成：冻结 recip 基线三次全链校准

按 Issue 授权，仅对冻结欧氏基线
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` 做了 **3 次同配置全链复跑**
（Stage2 → Stage3 → Stage4 → R2）；未改代码、输入、target，未重训候选。

关键源文件（`graphcoord.py`、`graphrecip.py`、`graphcoord_reference.py`、
`train_rqvae.py`、`model/*.py`）与 target SHA 均与 R2 206 一致。
`tests/test_graphrecip.py` 与 R2 源 tar 有一处差异，已记录；不影响训练。

| 复跑 | Stage2 run_id | SID SHA-256 | L3 collision | `l1_hard_er` | Stage3 hits | Stage4 | R2 |
|---|---|---|---:|---:|---:|---|---|
| r1 | `issue719_baseline_r1` | `608d38cc…` | 0.0474703 | 18.3348 | **2,104** | PASS | `376` |
| r2 | `issue719_baseline_r2` | `7d9e797d…` | 0.0466640 | 18.1968 | **2,227** | PASS | `377` |
| r3b | `issue719_baseline_r3b` | `56ed9149…` | 0.0471679 | 19.1740 | **2,372** | PASS | `378` |

三次 Stage3 均为 150/150、四卡、seed 42、beam 20，同 run trace；Stage4 均为
PASS / `archive_ready=true` / `issues=[]`。

- 范围：**min 2,104 / median 2,227 / max 2,372**；span **268 > 150**，已按 Issue
  记录为不确定性，但仍按规则用最高值。
- 原始 #500：**2,132**（仅披露，不参与计算）。
- **新 `baseline_ref(recip)` = 2,372**。
- **新 `S(recip)` = 2,372 + 30 = 2,402**。

### 复评

- `#716`（SignedGeodesicRecipRQ v2）：**2,115 < 2,402**，未通过。
- `#710`：2,105，仅记录。

复跑结果只用于校准，未用于挑选对候选有利的数字。由于 #716 低于新门槛，按
Issue 要求将自主新建下一个 recip 专家机制 Issue；本 Issue 关闭。

证据：`results/research/issue719/`（`REPORT.md`、`calibration.json`、
`RUN_LOG.md`、三份 `stage2_metrics_*.json`）。提交见关闭评论。
