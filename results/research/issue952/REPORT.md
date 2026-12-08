# Issue #952 REPORT — graphrecip 冻结欧氏基线单卡校准(3 次)

## 结论

三次单卡全链(Stage2 1000 + Stage3 150,global 4096):

| Run | hits | R@10 | SID sha | Stage4 | R2 |
|---|---:|---|---|---|---|
| R1 | **2,092** | `0.0844502` | `c602cff2…` | PASS | `r2:genrec/469/` |
| R2 | **1,869** | `0.0754481` | `48ff0b71…` | PASS | `r2:genrec/470/` |
| R3 | **1,791** | `0.0722994` | `b71e275e…` | PASS | `r2:genrec/471/` |

- 单卡范围:**min `1,791` / median `1,869` / max `2,092`**,span **301**(#700 阈值的两倍);
- **`baseline_ref_single(graphrecip) = 2,092`**;
- **`S_single(graphrecip) = 2,122`**;
- 四卡历史单列披露:`2,234.33`(四卡基线)、v23 `2,289`、`#729 2,282`、`#500 2,132`。

## 三次 Stage2(单卡,1024×4)

| Run | SID sha | L1_unique | L1_norm | prefix2 coll | triple coll | er |
|---|---|---:|---:|---:|---:|---:|
| R1 | `c602cff2…` | 248 | `0.03125` | `0.375630` | `0.050292` | `0.984277` |
| R2 | `48ff0b71…` | 251 | `0.01953` | `0.366358` | `0.046261` | `0.985285` |
| R3 | `b71e275e…` | 244 | `0.04688` | `0.370994` | `0.046059` | `0.985789` |

三次守卫均 **OK**;三次 Stage4 均 **PASS**(`archive_ready=true`,`issues=[]`)。

## 口径与适配

- 单卡:`world_size=1`,micro-batch 1024,**grad accumulation 4 → global 4096**,seed 42,1000 epochs;
- 冻结基线 `graphcoord/TIGER_2018_graphrecip_rq` 未改;校准副本
  `stage2_RQ-VAE/TIGER_2018_graphrecip_singlecard_calib_rq` 只加梯度累积 plumbing 与 `ARM_NAME`
  (`ADAPTER_DIFF.diff`),`model/*.py`、target、输入、seed 不变;
- 预检:基线 16 文件 SHA-256 已记录;target `ece35a2f…` 与 `graphrecip.TARGET_SHA256` 一致
  (`content_digest 6683b644…`)。

## 结论

`baseline_ref_single = 2,092`、`S_single = 2,122`;span 301 表明单卡 accum 口径的图recip
波动远大于 m3/m4,四卡 `2,234.33 / 2,289 / 2,282 / 2,132` 只作披露。后续 recip 候选一律用
`S_single = 2,122` 判定。
