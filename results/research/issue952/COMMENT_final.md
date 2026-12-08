## #952 graphrecip 冻结欧氏基线单卡校准完成 — **单卡参照 2,092 / S_single 2,122**

**三次单卡全链(Stage2 1000 + Stage3 150,global 4096):**

| Run | hits | R@10 | SID sha | Stage4 | R2 |
|---|---:|---|---|---|---|
| R1 | **2,092** | `0.0844502` | `c602cff2…` | PASS | `r2:genrec/469/` |
| R2 | **1,869** | `0.0754481` | `48ff0b71…` | PASS | `r2:genrec/470/` |
| R3 | **1,791** | `0.0722994` | `b71e275e…` | PASS | `r2:genrec/471/` |

- 范围 **min `1,791` / median `1,869` / max `2,092`**,span **301**;
- **`baseline_ref_single = 2,092`**;**`S_single = 2,122`**;
- 四卡历史单列披露:`2,234.33`、v23 `2,289`、`#729 2,282`、`#500 2,132`。

**三次 Stage2:** SID `c602cff2… / 48ff0b71… / b71e275e…`;L1_unique `248/251/244`,
L1_norm `0.03125/0.01953/0.04688`(守卫全 OK),prefix2 collision `0.3756/0.3664/0.3710`,
triple `0.0503/0.0463/0.0461`,`er 0.9843/0.9853/0.9858`。三次 Stage4 均 **PASS**。

**H1 成立:** 单卡 accum 口径使 graphrecip 基线相对四卡 `2,234.33` 下降约 142–443,span 301
(#700 阈值的两倍),四卡数字不能判定单卡候选。后续 recip 候选一律用 **`S_single = 2,122`**。

**边界:** 冻结基线 `graphcoord/TIGER_2018_graphrecip_rq` 未改;校准副本只加梯度累积 plumbing 与
`ARM_NAME`(`ADAPTER_DIFF.diff`),`model/*.py`/target/输入/seed 不变;预检 16 文件 SHA-256 与
target `ece35a2f…`(`content_digest 6683b644…`)一致;未改机制、未做多 seed(仅 3 次基线复跑)。
证据:`results/research/issue952/`(CALIBRATION.json / REPORT / VERDICT / DEFECTS /
STAGE2_METRICS_R* / STAGE4_AUDIT_R* / R2_UPLOAD_R* / ADAPTER_DIFF)。
