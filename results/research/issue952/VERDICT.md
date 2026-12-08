# Issue #952 VERDICT — graphrecip 单卡基线校准

## 判定:**完成(H1 成立)**

- 三次单卡全链:`2,092 / 1,869 / 1,791`,min/median/max = `1,791 / 1,869 / 2,092`,span `301`;
- `baseline_ref_single(graphrecip) = 2,092`;`S_single = 2,122`;
- 四卡历史 `2,234.33`(基线)、v23 `2,289`、`#729 2,282`、`#500 2,132` 单列披露;
- 本 Issue 时尚无 graphrecip 单卡候选;后续候选一律用 `S_single=2,122` 判定。

| # | 要求 | 结果 |
|---|---|---|
| C1 | 基线 SHA + target SHA | 通过(16 文件 + `ece35a2f…` / `6683b644…`) |
| C2 | 三次 Stage2 不同 run id + SID | 通过 |
| C3 | SID/三层 collision/L1_norm/er 先记录 | 通过 |
| C4 | 三次 Stage3 150/150、beam 20、24,772 行 | 通过 |
| C5 | hits/R@10/Stage4/R2 | 通过 |
| C6 | 单卡范围 + 四卡单列 | 通过 |
| C7 | `baseline_ref_single` / `S_single` | `2,092` / `2,122` |
| C8 | 后续候选规则 | `S_single=2,122` |
| C9 | R2 六件套 ×3 | 469 / 470 / 471 |
| C10 | 不改机制、不多 seed | 通过(仅 3 次基线复跑) |

## 结论

单卡 accum 口径对 graphrecip 的落差与波动最大(相对四卡基线 2,234 下降约 142–443,span 301);
四卡数字不能用于判定单卡候选。后续 graphrecip 迁移必须使用 `S_single = 2,122`。
