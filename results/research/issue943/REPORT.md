# Issue #943 REPORT — graphm3 冻结欧氏基线单卡校准(3 次)

## 结论

三次单卡全链(Stage2 1000 + Stage3 150,global 4096):

| Run | hits | R@10 | SID sha | Stage4 | R2 |
|---|---:|---|---|---|---|
| R1 | **1,872** | `0.0755692` | `c10f55ac…` | PASS | `r2:genrec/462/` |
| R2 | **1,847** | `0.0745600` | `18fd47de…` | PASS | `r2:genrec/463/` |
| R3 | **1,687** | `0.0681011` | `ebe78974…` | PASS | `r2:genrec/465/` |

- 单卡范围:**min `1,687` / median `1,847` / max `1,872`**,span **185**;
- **`baseline_ref_single(graphm3) = 1,872`**;
- **`S_single(graphm3) = 1,902`**;
- 四卡历史单列披露:`#653 = 2,301.33`、`#488 = 2,468`、v23 `2,414`、`#579 = 2,366`。

## 三次 Stage2(单卡,1024×4)

| Run | SID sha | L1_unique | L1_norm | prefix2 coll | triple coll | er |
|---|---|---:|---:|---:|---:|---:|
| R1 | `c10f55ac…` | 239 | `0.06641` | `0.438823` | `0.071054` | `0.980145` |
| R2 | `18fd47de…` | 239 | `0.06641` | `0.430054` | `0.075993` | `0.981758` |
| R3 | `ebe78974…` | 235 | `0.08203` | `0.433784` | `0.074179` | `0.977625` |

三次守卫均 **OK**;三次 Stage4 均 **PASS**(`archive_ready=true`,`issues=[]`)。

## 口径与适配

- 单卡:`world_size=1`,micro-batch 1024,**grad accumulation 4 → global 4096**,seed 42,1000 epochs;
- 冻结基线 `graphcoord/TIGER_2018_graphm3_rq` 未改;校准副本
  `stage2_RQ-VAE/TIGER_2018_graphm3_singlecard_calib_rq` 只加梯度累积 plumbing 与 `ARM_NAME`
  (`ADAPTER_DIFF.diff`),`model/*.py`、target、输入、seed 不变;
- 预检:基线 17 文件 SHA-256 已记录;target `25cc820c…` 与 `graphm3.TARGET_SHA256` 一致
  (`content_digest 48869ef8…`,valid 7,852)。

## 复评与结论

- 本 Issue 时尚无 graphm3 单卡候选;后续 v23/v28 形状候选必须用 **`S_single = 1,902`** 判定;
- 四卡 `2,301.33 / 2,468 / 2,414 / 2,366` 只作披露,不能直接比较;
- **H1 成立**:单卡 accum 口径使冻结 graphm3 基线相对四卡 `2,301.33` 下降约 429–614 hits,
  且三次跨度 185 已超过 #700 的 150 阈值。
