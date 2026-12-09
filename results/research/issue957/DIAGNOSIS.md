# Issue #957 DIAGNOSIS — graphffl 单卡基线

## 输入与 target 核对

- `graphffl.TARGET_SHA256 = 35653c73…`;`results/research/issue498/motif_ffl_coords.npz` 实测同 sha。
- 冻结树逐文件 SHA 记录在 `BASELINE_SHA256SUMS.txt`;执行副本仅改 trainer 的累积 plumbing 与 `ARM_NAME`(`ADAPTER_DIFF.diff`)。
- `forward.npz` sha 由 `graphffl.py` 在启动时校验。

## 三次结果

| Run | hits | R@10 | SID sha | L1_unique | prefix2 coll | triple coll | er | 守卫 |
|---|---:|---|---|---:|---:|---:|---:|---|
| R1 | 2049 | `0.0827144` | `82bb2996` | 237 | `0.432272` | `0.076194` | `0.979238` | OK |
| R2 | 1925 | `0.0777087` | `93dc3718` | 244 | `0.429147` | `0.072163` | `0.979641` | OK |
| R3 | 1766 | `0.0712902` | `18b7eb0e` | 241 | `0.431062` | `0.076900` | `0.977827` | OK |

- 范围 **min 1766 / median 1925 / max 2049**,span **283**;
- `baseline_ref_single(graphffl) = 2049`,`S_single(graphffl) = 2079`;
- 四卡历史(#700 `2,279.00`、v23 `2,292`、#683 `2,321`、#498 `2,304`)只披露:单卡最高比四卡 2,279 低 **230**。

## 诊断结论

1. graphffl 的单卡基线方差显著大于 m4(125)与 recip-k64(61):三次 `1,766–2,049`。
2. 按 Issue 规则仍取 max=2,049 作参照、+30 作 S;但必须在报告中标注 **S 的 +30 小于一次运行间 span 283**,
   后续 ffl 候选的判定需把这一口径风险单列,不能声称 30 hits 内即稳定显著。
3. 三次 guard 均 OK,Stage4 均 PASS,排除守门层导致的差异;差异来自 Stage2 训练本身的非确定性。
