# Issue #940 REPORT — graphm4 冻结欧氏基线单卡校准(3 次)

## 结论

三次单卡全链(Stage2 1000 epochs + Stage3 150 epochs,global 4096):

| Run | hits | R@10 | SID sha | Stage4 | R2 |
|---|---:|---|---|---|---|
| R1 | **1,945** | `0.0785161` | `9f1bdcbb…` | PASS | `r2:genrec/456/` |
| R2 | **1,820** | `0.0734700` | `40492368…` | PASS | `r2:genrec/458/` |
| R3 | **1,943** | `0.0784353` | `f3792787…` | PASS | `r2:genrec/459/` |

- 单卡范围:**min `1,820` / median `1,943` / max `1,945`**,span **125**;
- **`baseline_ref_single(graphm4) = 1,945`**;
- **`S_single(graphm4) = 1,975`**;
- 四卡历史 `#495 = 2,306` 单列披露,不参与范围。

## 复评(单卡参照)

| 候选 | hits | vs 1,945 | vs S=1,975 | 判定 |
|---|---:|---:|---:|---|
| **v32** | **1,984** | **+39** | **+9** | **POSITIVE** |
| v29 | 1,940 | −5 | −35 | NEGATIVE |
| v31 | 1,925 | −20 | −50 | NEGATIVE |
| v28 | 1,824 | −121 | −151 | NEGATIVE |
| v20(四卡,披露) | 2,372 | — | — | 不可直接比较 |

**H1 成立**:单卡 accum 口径本身把冻结欧拉基线从四卡 2,306 拉到 1,820–1,945;
v32 的 1,984 是唯一达到/超过 `S_single` 的候选(高 9 hits)。

## 三次 Stage2(单卡,1024×4)

| Run | SID sha | L1_unique | L1_norm | prefix2 coll | triple coll | er |
|---|---|---:|---:|---:|---:|---:|
| R1 | `9f1bdcbb…` | 247 | `0.03516` | `0.358496` | `0.037896` | `0.985688` |
| R2 | `40492368…` | 253 | `0.01172` | `0.354566` | `0.040818` | `0.984277` |
| R3 | `f3792787…` | 247 | `0.03516` | `0.357186` | `0.042431` | `0.984177` |

三次守卫均 **OK**;三次 Stage4 均 **PASS**(`archive_ready=true`,`issues=[]`)。

## 口径与适配

- 单卡:`world_size=1`,micro-batch 1024,**grad accumulation 4 → global 4096**,seed 42,1000 epochs。
- 冻结基线 `graphcoord/TIGER_2018_graphm4_rq` 未改;校准副本
  `stage2_RQ-VAE/TIGER_2018_graphm4_singlecard_calib_rq` 只加梯度累积 plumbing 与 `ARM_NAME`
  (`ADAPTER_DIFF.diff`),`model/*.py`、target、输入、seed 全部不变。
- 预检:基线 17 文件 SHA-256 已记录;target `adda84ae…` 与 `graphm4.TARGET_SHA256` 一致。

## 结论

`baseline_ref_single = 1,945`、`S_single = 1,975`;v32 = 1,984 **在单卡口径下成功**,
v31/v29/v28 为负。四卡与单卡口径差异(约 −361 hits)必须在后续对照中显式标注。
