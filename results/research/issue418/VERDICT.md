# Issue #418 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| 身份 manifest | run/SID/ckpt/shards/config | required | PASS |
| 目标逐行 | target_item/target_sid | checked vs SID | PASS |
| 完整唯一行 | 0..n_eval-1 | checked | PASS |
| hit/rank/recall | 一致 | checked | PASS |
| 实际协议 | world4/1024/4096/150/42/20 | manifest+test_final+log | PASS |
| 跨 run/SID/ckpt | 拒绝 | mixed checkpoint test | PASS |
| 缺身份/配置 | 拒绝 | missing manifest | PASS |
| 失败收据 | 所有异常 | wrapper | PASS |
| 合法同次 | 通过 | synthetic valid fixture | PASS |
| 旧产物 | 证据受限保留 | graphclin/bridge | PASS |

Implementation-only; no model/decode/training.

## Correction (Issue #420, appended)

The identity checks above were merge-side only; production Stage3 did not emit rank identity
receipts or `decode_trace_manifest.json`. #420 adds those at test time and makes merge verify
rank receipts, full generation/run identity, trace target_item/target_sid against predictions,
and actual completed-test evidence.
