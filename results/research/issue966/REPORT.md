# Issue #966 SimCIT v2 正式 Stage2/Stage3 运行记录

日期:2026-12-09。对象:`stage2_RQ-VAE/reproduce/TIGER_2018_simcit_rq`。单次完整 Stage2 + 冻结 Stage3;无调参、无多种子;因 Stage2 坍缩与框架 checkpoint 契约做了两次最小修复并重跑(记录如下)。

## 1. 授权版本与漂移

|项|授权值|最终值|
|---|---|---|
|候选提交|`351d7f0e0279`|`70119a987b`(最小修复)|
|配置 SHA|`f705a56c3187`|`01ad9c5081aa`(ALPHA_FINAL 0.01)|
|source_digest|`738b1e54…`|`9aac2380…`|

修复 1:**α 下限 1e-4 → 0.01**。首轮正式 Stage2 `stage2_bccc0596…` 在 α→0 后 collision 从 0.26 反弹到 **0.4615**,checkpoint 重载差 39/9,922;按 Issue 坍缩条款在同一 ARM 内修复。
修复 2:**checkpoint 布局** `encoder.mlp.*` + `layers.<i>.embed.weight`。原 `encoder.0.*`/`quantizer.codebook` 被 `sid_quality` 判 unreadable,Stage3 拒绝启动;修复只改模块命名与 α 值,不改数学。

## 2. 正式 Stage2(最终)

|项|值|
|---|---|
|run|`stage2_f452a590dc4d44a89fe689d1183c80ac`|
|配方|单卡、batch 4096、per-batch Adam `lr=1e-4`、1000 epoch、seed 42、α 0.2→0.01/3000 step|
|wall|88.4 s|
|官方 SID|`6ce437bbe50c6183ab5bcb1ec9876546d15380667ec91f2688a0f7f59dc9da64`|
|collision|**0.24743**(官方 checkpoint 导出);训练器终点 0.24783;导出闸门重写 38 条后差异 0|
|重载|官方 `item_sids.json` 差异 **0/9,922**|
|逐层|active `[138,195,215]`;perplexity `43.52/76.14/100.80`;`K_eff=22.40`|
|sid_quality|collision 0.2474(ALLOW);quant_error 5.870、effective_rank 10.874(告警,不阻断)|

collision 轨迹:50 `0.332`,100 `0.215`,150 `0.157`,500 `0.18`,900 `0.152`,950 `0.231`,1000 `0.248`;α→0.01 后无 >0.40 反弹。

分层记录:L1 Hard ER **0.869583**、L1 distinct **138**、不同 L2 前缀 **2,751**、不同三码 **7,467**、L3 collision 0.24743、`H(L3)-H(L3|L2)` = **1.729115 bit**、`H(L3|L2)` 4.926179 bit;记录 `results/stage2_RQ-VAE/TIGER_2018_simcit_rq/stage2_metrics/6ce437bb….json`。

## 3. Stage3

|项|值|
|---|---|
|generation|`results/stage3_T5Train/TIGER_2018_simcit_rq/logs/Amazon_2018_Instruments/Dec-09-2026_15-03-01`|
|协议|单卡、per-rank 1024、infer 512、150 epoch、beam 20、seed 42|
|checkpoint SHA|`22fb13ac4d9bd9a4ae89fc1b2d5640cb1b9de3a4221029e8888a7762023d1416`|
|**test_R@10**|**0.072138**|
|R@5|0.059422|
|NDCG@5|0.051412|
|NDCG@10|0.055515|
|n_eval|24,772|
|trace|24,772 行、`rank_mismatches=0`、`sid_in_final=0.085984`、`L1_rank_median=7`|

对比基线 `TIGER_2018_beh_rq` 0.1036:**-0.031462**(相对 -30.4%);高于 0.065 采纳线。

## 4. 验真与归档

- Stage4:`PASS`,`archive_ready=true`,`issues=[]`。
- R2:**`r2:genrec/483/`**,40 文件,六件套齐全。
- v2 对齐证据已更新到最终候选:`70119a987b88__01ad9c5081aa__arXiv_2506.16683v1.json`(`source_digest 9aac2380…`,`config 01ad9c50…`);`audit_ten.py --all` → SimCIT **ALIGNED**,全仓 **25/25 ALIGNED**。
- 最终树 1-epoch:collision 0.1926、active `[243,242,250]`、K_eff 22.65、reload 0;50-epoch 哨兵:collision 0.2997、active `[131,179,207]`、K_eff 14.39、reload 0。

## 5. 判定

正式 Stage2 终点 collision 0.2474 < 0.40,Stage3 **test_R@10 = 0.072138** > 0.065;Stage4 PASS,R2 483。未再重跑、未调参、未换种子。风险留档:quant_error/effective_rank 双告警;α 下限 0.01、每层码本与 latent 标准化均为论文外的可训练适配,已写入 `information_loss`。
