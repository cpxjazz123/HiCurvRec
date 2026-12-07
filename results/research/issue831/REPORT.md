# Issue #831 — AdaSID v2 对齐版完整 Stage2 + Stage3(单次、单种子、冻结协议)

## 执行身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq` |
| 候选提交 | `0f4ac531e5fd2f4012542ee914b3ad4489a2c73c` |
| 配置 SHA-256 | `1c5731f603b07a40a7991d724ce64c231d1c306723d9610b9db6fc983e2a3fd4` |
| 对齐证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_adasid_rq/alignment/0f4ac531e5fd__1c5731f603b0__issue829.json`(v2 ALIGNED,8/8) |
| Stage2 run_id | `stage2_d8f85ea3b4d24b98a6d562d53f5481a9` |
| SID | `.../result/item_sids.json`,sha256 `cae5a451dc3efccfef38e0081947deb093b9afcfb2080e7ad9d095031f5a9182` |
| Stage2 checkpoint | `rqvae_best.pth`,sha256 `6e569520e8ee3df86222c9e107900208868b71df04d8b4f83a95329f9006cde1` |
| Stage3 generation | `results/stage3_T5Train/TIGER_2018_adasid_rq/logs/Amazon_2018_Instruments/Dec-07-2026_22-54-16` |
| Stage3 trainer SHA-256 | `83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf` |
| Stage3 checkpoint SHA-256 | `7fcc50dd3ea129ac1903d4dd08693792ade77fca5ad37e0d1de9cba1f09827a7` |

固定配置:`EPOCHS=1000`、`SCHEDULE_EPOCHS=1000`、`BATCH_SIZE_PER_RANK=4096`、`LR=1e-3`、`WARMUP_EPOCHS=50`、AdamW、`PER_BATCH_OPTIMIZER_STEP=true`(3 steps/epoch)、码本 `(256,256,256)`、`BETA=0.25`、`λ_col^min=0.05`、`λ_cf^max=0.25`、τ 按跨 epoch 全局优化步推进、`SEED=42`。

## Stage2(1000 epoch,单次正式运行,155.3 s)

| 指标 | 值 |
|---|---|
| 最终 L3 碰撞率(trainer 表) | **0.041927**(raw unique 9506/9922) |
| 分层占用(used codes) | **62 / 225 / 256** |
| `K_eff`(epoch 1000) | **41.467 / 180.322 / 154.61**(`O_pi` = 0.02412 / 0.005546 / 0.006468) |
| `L_col^ada` 终值 | **0.0**(全 1000 epoch 恒为零:所有候选对通过语义门) |
| `L_cf` 终值 | 4.7107(λ_cf = 0.24990,τ = 0.99959) |
| `λ_col(τ)` 终值 | 0.050393(τ → 1) |
| checkpoint 重载一致性 | **differing_items = 0 / 9922**(trainer 出口口径,`float32_matmul_precision=high`),reload collision = 0.041927 = reported |
| Stage3 实际读取的 SID | 框架按 checkpoint 重导出(`export_manifest.json`:`rewritten_from_checkpoint=true`,`original_differing_items=112`);该表 sha256 `cae5a451…`,unique 9509,碰撞率 **0.041625** |
| 分层指标(§63,基于 Stage3 SID) | L1 Hard ER **7.11974**;L1 正前缀命中率 0.18650;不同 L2 前缀 4583;不同三码 9509;L3 Collision 0.041625;L3 Refinement Gain **1.63515 bit**;prefix entropy 5.5698 / 11.5416 / 13.1767 bit |

碰撞率轨迹(每 50 epoch):0.4389 → 0.3198 → 0.2395 → … → 0.0659(500)→ 0.0419(1000);`K_eff` L3 从 1.022 单调升到 154.61,无坍缩。

## Stage3(150 epoch,冻结协议,in-test trace)

实际协议:单卡 `world_size=1`、per-process `batch_size=1024`(global 1024)、`infer_size=512`、150 epochs、seed 42、beam 20、`NO_EVAL=True`、`SKIP_TEST=False`、`torch.compile`。与 Issue 模板的差异如实记录:仓库现行 trainer 为 `83618216…`(非 `a0780aa6…`),单卡 batch 为 **1024**(非 4096),其余冻结超参一致。

| 指标 | AdaSID v2(本次) | 旧 v1(#793) |
|---|---|---|
| test_R@5 | 0.062813 | 0.067052 |
| **test_R@10** | **0.074399** | **0.079889** |
| test_NDCG@5 | 0.055091 | 0.058403 |
| test_NDCG@10 | 0.058821 | 0.062554 |
| Stage2 L3 collision | 0.041927 | 0.181516 |
| n_eval | 24772 | 24772 |

v2 把 L3 碰撞率从 0.1815 压到 0.0419,但 `test_R@10` 反而下降 0.0055(0.0744 vs 0.0799);仍高于当前采纳门槛 0.065。

## in-test decode trace(`RECORD_DECODE_TRACE=True`,final test 同轮)

| 项 | 值 |
|---|---|
| `decode_trace.npz` | 24772 行,sha256 `f478c42950f502b80ba36810637c0b275bf29fbcaef839c4c0ad77e5f4093848` |
| `decode_trace_manifest.json` | world_size=1、batch 1024、global 1024、epochs 150、seed 42、beam 20、rank0 shard sha256 `81d32164…` |
| `decode_trace_table.csv` | 24772 行,含 checkpoint/SID SHA 列 |
| `rank_mismatches` | **0**(轨迹逐样本复现归档 target rank) |
| 轨迹统计 | `sid_in_final` 0.08998;L1 rank 中位数 10;stage_share step1/2/3 = 0.342 / 0.517 / 0.048 |

## 归档与审计

- Stage4 audit: `results/research/stage4/audits/audit_20261207T122113Z.json` → **PASS**,`archive_ready=true`,issues 0。
- R2:`r2:genrec/426/`,43 个文件(六件套齐全:`TIGER_2018_adasid_rq/stage2_source.tar.gz`、`item_sids.json`、`rqvae_best.pth`、`recall.json`、`decode_trace.npz`、`decode_trace_table.csv`),逐文件 SHA-256 见 `results/research/issue139/r2_ledger.json`。

## 结论

- 机制对齐(v2,ALIGNED)的前提下,AdaSID 的最终判断指标为 **test_R@10 = 0.074399**,通过 §25 的 0.065 门槛,但低于同机制 v1 的 0.079889。
- v2 的收益体现在 SID 质量:碰撞率降低 4.3 倍、三层 `K_eff` 大幅提升、`L_col^ada` 因语义门全程未激活(已如实记录,机制未被训练信号驱动)。
- 按 §19g 不重跑、不调参、不换种子;本次单次运行即定论。
