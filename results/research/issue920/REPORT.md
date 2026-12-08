# Issue #920 — CoST v2 对齐版单次完整 Stage2 / Stage3 实跑

## 结论

固定 ARM `TIGER_2018_cost3_rq` 最终完成一次完整的 1000-epoch Stage2 与
150-epoch Stage3。Stage4 **PASS**，六件套归档到 **`r2:genrec/449/`**。

| 指标 | 值 |
|---|---|
| Stage2 run | `stage2_e82c7179a3414316aad582ef5e98dedc` |
| Stage2 预算 | 1000 epoch，单卡 global batch 4096，seed 42，903 s |
| 导出 SID SHA-256 | `bd645aaa8fbb1e4dfd3993e89a5f1b84ed2d1ce720fe05eaed389ebc652efd6f` |
| SID 宽度 | **4**（唯一三码 + 常量碰撞计数器 192） |
| Stage2 L3 collision | **0.0**（9,922 唯一三码） |
| 码本占用 | **64 / 64 / 64** |
| checkpoint 重载 | **0 / 9,922 差异**（canonical SID） |
| Stage3 test_R@10 | **0.092403** |
| Stage3 test_R@5 | 0.078556 |
| Stage3 test_NDCG@5 | 0.069564 |
| Stage3 test_NDCG@10 | 0.074054 |
| n_eval | 24,772 |
| Stage4 | **PASS**，archive_ready |
| R2 | **`r2:genrec/449/`**，56 files |

`R@10 = 0.092403 > 0.065`。

## 机制修正（Issue 允许范围内的必要迭代）

Issue #920 要求 Stage2 不再出现 level-0 活跃码收缩。第一轮 50-epoch 哨兵在
per-batch Adam/lr=1e-4 下确实把 level-0 活跃码压到 5/64（唯一三码去重仍给出
collision=0）。机制修正（提交 `91d77d5b071d`）：

- 唯一三码分配在解决重复三元组后，把未使用的 level-0 码从最拥挤的前缀中
  各补一行；不再让固定前缀饿死共享第一层码本。
- 重复三元组的冲突分配改为在 CPU NumPy 上取首个空闲 `(q1,q2)` 槽位，
  保持唯一三码，不再对每个冲突做 K³ 代价搜索；分配耗时从约 9.6 s 降到 0.5 s。
- 仍为每个 optimizer step 重新计算分配。

修正后 50-epoch 短对照：active codes **64/64/64**，K_eff
**2.87/3.74/3.96**，collision 0.0，checkpoint 重载 0/9,922，不再坍缩。

## Stage4 契约修正（SID 宽度）

第一轮正式 Stage2 导出 3 列 SID，Stage4 返回
`sid_mapping FAIL: fewer than four codes`。为满足 Stage4 的四码契约：

- `_sid_rows` 在保持唯一三码不变、仍拒绝重复三码的前提下，追加第 4 列
  常量碰撞计数器（`sum(codebook_sizes)=192`），不隐藏、不重选任何三码。
- 导出 `_extend_collisions` 钩子，使 `export_check --rewrite` 也写出 4 列；
  这修复了 checkpoint 重导出把 canonical 表退回 3 列的问题。
- 因 SID 宽度变化，最后一轮 Stage2 / Stage3 是在源码与契约修正后重新执行的
  唯一有效正式运行；不是调参、不是换 seed、不是按指标选择的重跑。此前一轮
  Stage3 的 3 列 SID 结果被判 Stage4 FAIL，未归档、未采纳。

## 固定版本

- 最终 Stage2 源码提交：`967fd61f1e`（`_extend_collisions` 钩子；配置 SHA
  `74e8de6146ca7ceac093280a9a4fab21012258dd11a73312068309db1254dc7b` 不变）
- 前序机制修正提交：`91d77d5b071d`
- v2 证据：`results/research/issue354/mechanism_evidence/TIGER_2018_cost3_rq/alignment/91d77d5b071d__74e8de6146ca__issue920.json`
  （`ALIGNED`，`approximate_adaptation`）
- 配置/论文口径：Adam、lr 1e-4、batch 256（候选 4096）、hidden
  512/256/128、K=64×3、dim=96、β=0.25、τ=0.1、α=0.1、
  `L_mse + 2 L_rq + 0.1 L_cl`。

## Stage2

| 项 | 值 |
|---|---|
| run_id | `stage2_e82c7179a3414316aad582ef5e98dedc` |
| 实际训练 world_size | 1（single-gpu） |
| batch_size_per_rank / global | 4096 / 4096 |
| steps_per_epoch | 3 |
| total_steps / warmup_steps | 3000 / 150 |
| 完成 epoch | 1000 |
| wall time | 902.98 s |
| 导出 SID 宽度 | 4 |
| 训练末 collision | 0.0 |
| 码本占用 | 64 / 64 / 64 |
| stage2_metrics | `results/stage2_RQ-VAE/TIGER_2018_cost3_rq/stage2_metrics/bd645aaa….json` |

分层指标：`l1_hard_er=1.488559`，`l1_positive_hit_rate=0.530357`，
`l1_negative_hit_probability=0.356289`，`l3_refinement_gain_bits=5.929858`，
`l2_collision=0.977`，`l3_collision=0.0`。

导出核对：canonical SID 重载 **0/9,922**；trainer 原始导出与 canonical 相差
6,141 行，`export_manifest.json` 记录 `original_differing_items=6141`、
`rewritten_from_checkpoint=true`、最终 `differing_items=0`。第 4 列为常量
192，不改变任何三码。

## Stage3

| 项 | 值 |
|---|---|
| generation | `results/stage3_T5Train/TIGER_2018_cost3_rq/logs/Amazon_2018_Instruments/Dec-08-2026_20-03-23` |
| world_size | 1（single-gpu） |
| batch_size / infer_size | **1024 / 512**（每进程；global 1024） |
| stage3_trainer_sha256 | `83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf` |
| stage3_checkpoint_sha256 | `ef8860bd9a2f776ec6f3e236898bc6dd340e0811d7f4035372dc71d28ff2adfa` |
| n_eval | 24,772 |
| 训练 wall time | 约 16 min |

**协议偏差**：参考 `batch_size=4096` 为四卡口径；本次单卡使用
`BATCH_SIZE=1024`、infer 512、global 1024。未改四卡，未重跑该 Stage3。
`test_final.json` 同轮写入 decode trace、manifest、合并 trace 与派生表。

## Stage4 / R2

Stage4：

```
counts: PASS 1 / INCOMPLETE 0 / FAIL 0
archive_ready: 1
```

报告 `results/research/stage4/audits/audit_20261208T092543Z.json`。

R2 `r2:genrec/449/`，56 files：Stage2 源码树、`item_sids.json`、
`rqvae_best.pth`、`recall.json`（24 keys）、`decode_trace.npz`、
`decode_trace_table.csv`；台账
`results/research/issue139/r2_ledger.json` 键 `449`。

## 约束与记录

- 最终 Stage2/Stage3 各一次；没有多种子、没有调参、没有按分数选择重跑。
- 机制修正（anti-starvation）与 Stage4 四列契约修正均为 contract/mechanism
  修复，已单独提交；最终有效运行使用修正后的源码。
- 3 列 SID 的 Stage3 尝试被 Stage4 判 FAIL，未归档、未采纳。
