## #943 graphm3 冻结欧氏基线单卡校准完成 — **单卡参照 1,872 / S_single 1,902**

**三次单卡全链(Stage2 1000 + Stage3 150,global 4096):**

| Run | hits | R@10 | SID sha | Stage4 | R2 |
|---|---:|---|---|---|---|
| R1 | **1,872** | `0.0755692` | `c10f55ac…` | PASS | `r2:genrec/462/` |
| R2 | **1,847** | `0.0745600` | `18fd47de…` | PASS | `r2:genrec/463/` |
| R3 | **1,687** | `0.0681011` | `ebe78974…` | PASS | `r2:genrec/465/` |

- 范围 **min `1,687` / median `1,847` / max `1,872`**,span **185**;
- **`baseline_ref_single = 1,872`**;**`S_single = 1,902`**;
- 四卡历史单列披露:`#653=2,301.33`、`#488=2,468`、v23 `2,414`、`#579=2,366`。

**三次 Stage2:** SID `c10f55ac… / 18fd47de… / ebe78974…`;L1_unique `239/239/235`,
L1_norm `0.06641/0.06641/0.08203`(守卫全 OK),prefix2 collision `0.4388/0.4301/0.4338`,
triple `0.0711/0.0760/0.0742`,`er 0.9801/0.9818/0.9776`。三次 Stage4 均 **PASS**。

**H1 成立:** 单卡 accum 口径使 graphm3 冻结基线相对四卡 `2,301.33` 下降约 429–614 hits,
三次跨度 185 已超过 #700 的 150 阈值。本 Issue 尚无 graphm3 单卡候选;后续 v23/v28 形状候选
一律用 **`S_single = 1,902`** 判定,四卡数字只作披露。

**边界:** 冻结基线 `graphcoord/TIGER_2018_graphm3_rq` 未改;校准副本只加梯度累积 plumbing 与
`ARM_NAME`(`ADAPTER_DIFF.diff`),`model/*.py`/target/输入/seed 不变;预检 17 文件 SHA-256 与
target `25cc820c…`(`content_digest 48869ef8…`)一致;未改机制、未做多 seed(仅 3 次基线复跑)。
证据:`results/research/issue943/`(CALIBRATION.json / REPORT / VERDICT / DEFECTS /
STAGE2_METRICS_R* / STAGE4_AUDIT_R* / R2_UPLOAD_R* / ADAPTER_DIFF)。
