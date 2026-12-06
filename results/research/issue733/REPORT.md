# Issue #733 — GRIT-VQ 对齐版完整 Stage2/Stage3 记录

## 对齐身份
- ARM：`stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq`
- 固定候选：`4e84df58a52b9340193cf7f5a8b1689adcc5f3e8`
- 候选源 digest：`a45a423ffe1b21d6c4a41ad3c58b710771b129aedc8cdfa46a57ac11a716f753`
- 配置 SHA-256：`89025595906aa434821729af0da39e155bbdaa17894ed1500bb43d71cc0c1daf`
- 独立审计：`audit_ten.py` 10/10 `ALIGNED`；GRIT 当前证据 `4e84df58a52b__89025595906a__issue731.json`。

## Stage2（单卡）
| 项 | 值 |
|---|---|
| run ID | `stage2_23ec79cc330d43f0b677117d7e6df49e` |
| 实际源码快照 digest | `85d2b23b681d4f11e193ede6dbd9d75ab5eb08fb81b3de685d4ca6cc1e2bc0a3` |
| 协议 | world 1，train batch 4096（global 4096），1000 epochs，seed 42 |
| SID SHA-256 | `e707730727e9a177cb7618db5b0e539206214c956b903cd45fca20812249433e` |
| checkpoint SHA-256 | `d938c89e7fdb8ac78f318089f07f233220be5a4ddf16b946f5fac3f1ef8aab12` |
| 三码 collision | **0.7958073**（2,026 / 9,922） |
| 逐层占用（前三码） | 57 / 60 / 194 |
| 完整 SID 唯一 | 9,922（行宽 4） |
| L1 Hard ER | 3.3781 |
| 独立重载 | `same_l1=1.0`、`same_l3=1.0`、`differing_items=0` |

## Stage3（单卡）
| 项 | 值 |
|---|---|
| generation | `Dec-06-2026_15-28-08` |
| trainer SHA-256 | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` |
| beam SHA-256 | `22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6` |
| world / batch / infer | 1 / 4096 / 512 |
| epochs / seed / beam | 150 / 42 / 20 |
| n_eval | 24,772 |
| Recall@10 | **1,982** (0.08000968835782335) |
| Recall@5 | 1,640 (0.06620377845955111) |
| NDCG@10 / NDCG@5 | 0.0610715974 / 0.0566082010 |
| Stage3 checkpoint SHA-256 | `721925539c2fb3956f2f9d30dc8546b745b4a3525dd67c17b357acbf14abb429` |
| collision waiver | `true`（collision 0.7958073 ≥ 0.40，按 Issue #733 越闸记录） |

## Artifacts / limitation
- Stage2：`results/stage2_RQ-VAE/_runs/stage2_23ec79cc330d43f0b677117d7e6df49e/TIGER_2018_grit3_rq/result/`；分层指标 `results/stage2_RQ-VAE/TIGER_2018_grit3_rq/stage2_metrics/e707…json`。
- Stage3：`results/stage3_T5Train/TIGER_2018_grit3_rq/logs/Amazon_2018_Instruments/Dec-06-2026_15-28-08/`；`predictions/rank0.jsonl` 与 `test_final.json` 已生成。
- 固定快照 `9956a50d` 在 in-test decode trace 功能之前，因此没有 `decode_trace.npz` / `decode_trace_table.csv`；没有 replay 补写（固定快照 + 同次 beam 约束）。这是获授权快照的协议限制，不是训练失败。

## 判定
对齐已由既有独立证据确认；本次按固定身份完成单卡 Stage2 与 Stage3 实跑并记录实际结果。三码 collision 超 0.40，Stage3 以 `collision_gate_waived=true` 进入，实际 Recall@10 为 1,982。未调参、未重复训练。
