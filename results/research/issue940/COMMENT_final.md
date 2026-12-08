## #940 graphm4 冻结欧氏基线单卡校准完成 — **单卡参照 1,945 / S_single 1,975;v32 1,984 达标**

**三次单卡全链(Stage2 1000 + Stage3 150,global 4096):**

| Run | hits | R@10 | SID sha | Stage4 | R2 |
|---|---:|---|---|---|---|
| R1 | **1,945** | `0.0785161` | `9f1bdcbb…` | PASS | `r2:genrec/456/` |
| R2 | **1,820** | `0.0734700` | `40492368…` | PASS | `r2:genrec/458/` |
| R3 | **1,943** | `0.0784353` | `f3792787…` | PASS | `r2:genrec/459/` |

- 范围 **min `1,820` / median `1,943` / max `1,945`**,span **125**;
- **`baseline_ref_single = 1,945`**;**`S_single = 1,975`**;
- 四卡历史 `#495 = 2,306` 单列披露,不参与范围。

**复评(单卡参照):**

| 候选 | hits | vs 1,945 | vs S=1,975 | 判定 |
|---|---:|---:|---:|---|
| **v32** | **1,984** | **+39** | **+9** | **POSITIVE** |
| v29 | 1,940 | −5 | −35 | NEGATIVE |
| v31 | 1,925 | −20 | −50 | NEGATIVE |
| v28 | 1,824 | −121 | −151 | NEGATIVE |
| v20(四卡) | 2,372 | — | — | 仅披露 |

**H1 成立:** 单卡 accum 口径本身把冻结欧氏基线从四卡 2,306 拉到 1,820–1,945(约 −361);
v32 是唯一达到/超过 `S_single` 的候选。

**三次 Stage2:** SID `9f1bdcbb… / 40492368… / f3792787…`;L1_unique `247/253/247`,
L1_norm `0.03516/0.01172/0.03516`(守卫全 OK),prefix2 collision `0.3585/0.3546/0.3572`,
triple `0.0379/0.0408/0.0424`,`er 0.9857/0.9843/0.9842`。三次 Stage4 均 **PASS**。

**口径与边界:** 冻结基线 `graphcoord/TIGER_2018_graphm4_rq` 未改;校准副本只加梯度累积 plumbing
与 `ARM_NAME`(`ADAPTER_DIFF.diff`),`model/*.py`/target/输入/seed 不变;预检 17 文件 SHA-256
与 target `adda84ae…` 一致。未改机制、未做多 seed(仅 3 次基线复跑)。
证据:`results/research/issue940/`(CALIBRATION.json / REPORT / VERDICT / DEFECTS / STAGE2_METRICS_R* /
STAGE4_AUDIT_R* / R2_UPLOAD_R* / ADAPTER_DIFF)。
