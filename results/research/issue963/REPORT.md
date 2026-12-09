# Issue #963 CARD / NU-RQ-VAE 单卡正式 Stage2/Stage3 运行记录

日期:2026-12-09。对象:`stage2_RQ-VAE/reproduce/TIGER_2018_card_rq`。本 Issue 只跑一次正式 Stage2 与一次冻结 Stage3,无重跑、无调参、无多种子。

## 1. 锁定与输入

|项|值|
|---|---|
|Stage2 提交|`8648499147a4918a18ba4001f9c747a7ff1ca395`|
|候选子树|`ddea38b53d54e9e004056f8defca760f34968cdc`|
|`config/train_config.json`|`6551f6f2a016455949e8fa2d7a5bbde08df176d72ee965d79081db02e06e309b`|
|target SHA-256|`9be025665e1cf400833469274ce6c5d535c1f6d518361a2a2a2e2ecb67a1fbb9`|
|配方|单卡,micro-batch 1024,grad accumulation 4 -> global 4096,1000 epoch,seed 42,KMeans `random_state=42`|
|Stage2 run|`stage2_db3d2e910f02422bb0d41fea8a84ae9c`|
|Stage2 结果|`results/stage2_RQ-VAE/_runs/stage2_db3d2e910f02422bb0d41fea8a84ae9c/TIGER_2018_card_rq/result`|
|Stage3|单卡、per-rank 1024、150 epoch、beam 20、seed 42,同轮 trace|

## 2. Stage2 记录

- 1-epoch smoke:PASS(entry;collision 0.032554;behavior_graph NOT_APPLICABLE)。
- 正式训练:1000/1000 epoch,`checkpoint_selection=final_epoch`,wall **109.238 s**。
- 官方 SID(checkpoint 导出):`item_sids.json` SHA-256 `140427ca…c3817`,**三码 collision 0.111066**(8,820 个不同三码 / 9,922 商品)。
- checkpoint `rqvae_best.pth` SHA-256 `abc4792b…e5bc`;重载后与官方 SID 差异 **0/9,922**。
- 训练器内存导出 collision 0.330175;导出闸门把 **8,772** 个条目按 checkpoint 重写后差异为 0(`original_differing_items=8772, rewritten_from_checkpoint=true`)。差异来自死码复活把码字替换为残差样本后产生的近重复中心,浮点非确定性会翻转 argmin;官方 SID 是 checkpoint 导出、可复现口径。

### 逐层与码本

|指标|L1|L2|L3|
|---|---|---|---|
|活跃码|248/256|242/256|256/256|
|perplexity|195.67|76.94|156.04|
|top1 share|0.0211|0.0612|0.0429|

- `K_eff = 1.2016761998308978`;`O_π` 未单独记录于本表。
- sid_quality:collision 0.111066 < 0.40(ALLOW);diagnostic `quant_error=3.790930`、`effective_rank=1.603896`,均触发告警(阈值 0.035–0.100 / < 8.0),但按 §89 只记录不阻断。
- 分层记录:L1 Hard ER **0.978936**,L1 distinct **248**,不同 L2 前缀 **4,500**,不同三码 **8,820**,L3 collision **0.111066**,`H(L3)-H(L3|L2)` = **2.288872 bit**,`H(L3|L2)` = **4.996859 bit**;记录文件 `results/stage2_RQ-VAE/TIGER_2018_card_rq/stage2_metrics/140427ca160ba48efad0515fa3c4593a5f4f4198daf6bf861a6e67c8662c3817.json`。

### 死码复活计数(锁定源码的确定性 replay 插桩)

正式源码没有逐次打印复活数;为满足本 Issue 的记录要求,从同一源码快照导入并只包一层计数器重放同一 1000-epoch 配方(诊断,不是第二次实验记录):

|项|值|
|---|---|
|`restart_dead_codes` 调用|4,000(1000 epoch x (epoch 起点 1 + 每 step 3))|
|复活码总数|944,210|
|有复活的调用|3,994|
|单次最多复活|427|

解释:每步约 41% 的码(3x256=768)被替换,码本处于高churn状态;终点活跃码与 `K_eff` 未见硬退化,但近重复中心是训练器内存 SID 与 checkpoint SID 大量不一致的直接原因。该现象已记录为风险,未触发本 Issue 的"K_eff/活跃码退化"重跑条件。

### 变换参数

`a_mean=0.691220`、`b_mean=0.690613`(下界 0.677/0.678);`log_scale_mean=4.932711`;`|shift|_mean=0.024191`。非均匀变换未饱和。

## 3. Stage3 记录

- generation:`results/stage3_T5Train/TIGER_2018_card_rq/logs/Amazon_2018_Instruments/Dec-09-2026_14-00-52`
- 150/150 epoch,world_size 1,per-rank batch 1024,global 1024,beam 20,seed 42;checkpoint SHA-256 `6b9bc5c9…903e`。
- **test_R@10 = 0.075488**,R@5 = 0.063459,NDCG@5 = 0.055546,NDCG@10 = 0.059447;`n_eval = 24,772`。
- 同轮 trace:`decode_trace.npz` 24,772 行,`rank_mismatches = 0`,`sid_in_final_rate = 0.090061`,`L1_rank_median = 43`,npz SHA-256 `13bff111…82f3`;trace shard/manifest 与 checkpoint/SID SHA 一致。
- 与冻结基线 `TIGER_2018_beh_rq`(0.1036)相比:**-0.028112**(相对 -27.1%);高于 0.065 采纳线,低于基线。

## 4. 验真与归档

- `stage4_audit --arm TIGER_2018_card_rq`:**PASS**,`archive_ready=true`;审计文件 `results/research/stage4/audits/audit_20261209T032154Z.json`。
- R2:`r2:genrec/481/`,**50 files**,台账 `results/research/issue139/r2_ledger.json` 的 `481` 项;六件套(Stage2 源码、item_sids、rqvae_best、recall 记录、decode_trace.npz、decode_trace_table.csv)齐全。
- 完整数字见 `results/research/issue963/measurements.json`。

## 5. 判定

机制在真实运行路径上完成单卡全链,Stage3 `test_R@10 = 0.075488 > 0.065`,达到采纳线;但低于冻结欧氏基线 0.1036。记录为"过采纳线、低于基线"的复现结果。未重跑、未调参、未换种子。

风险留档:死码复活 churn 944,210/4,000 calls;`K_eff=1.202`(刚高于 1.1);`quant_error=3.791`、`effective_rank=1.604` 双告警;训练器内存 SID 与 checkpoint SID 原始差异 8,772,已由导出闸门按 checkpoint 重写为 0。后续候选若要复现该机制,应优先稳定码本(减少复活churn),否则 SID 对浮点非确定性敏感。
