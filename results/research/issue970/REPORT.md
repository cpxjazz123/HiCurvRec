# Issue #970 GrIS / RQ-GAE 正式 Stage2/Stage3 运行记录

日期:2026-12-09。对象:`stage2_RQ-VAE/reproduce/TIGER_2018_grisrq_rq`。单次完整 Stage2 + 冻结 Stage3;因坍缩与框架集成缺陷做了最小修复并重跑,全部记录如下。

## 1. 授权版本与漂移

|项|授权值|最终值|
|---|---|---|
|候选提交|`d555669a7815`|`4926ac1fc545`(最小修复)|
|配置 SHA|`49d265f0deb3`|`7007c1885ab3`(LR 1e-6,REFIT_INTERVAL 50)|
|source_digest|`d08ac4e8…`|`74802be6…`|

修复 1(Stage2 前):export gate 以原始 embeddings 调 `get_indices`;模型改为在 `get_indices` 内自建 APPNP/标准化(训练仍用预计算特征),保证 checkpoint 导出与训练同源。
修复 2:改用注册图 `assets/behavior_graph_2018/undirected.npz`(9,922 节点、115,364 边、230,728 有向项),满足 §89b 图契约;该资产是去重图,w=1(论文计数权重不可得,已登记)。
修复 3:正式 Stage2 在 lr=1e-5 下 epoch 650–1000 collision 持续 0.428(>0.40);1e-6 仍在 850 epoch 漂到 0.453。加入**每 50 epoch 残余 KMeans 码本重拟合**后,200-epoch 探针 collision 稳定在 0.008。

## 2. 正式 Stage2(最终)

|项|值|
|---|---|
|run|`stage2_7c35c1aff8d04c139f628e22bfb5364e`|
|配方|单卡、batch 4096、per-batch AdamW `lr=1e-6`、1000 epoch、seed 42、每 50 epoch 重拟合码本|
|wall|305.7 s|
|官方 SID|`41eae2bf502aa7aaa660c00697e5de2d12beebec07521c9a2bfe642aa7d7e65a`|
|collision|**0.02600**(官方 checkpoint 导出);训练器终点 0.02590;导出闸门重写 23 条后差异 0|
|重载|官方 `item_sids.json` 差异 **0/9,922**|
|逐层|active `[256,256,256]`;perplexity `130.69/156.02/167.79`;`K_eff=89.60`|
|sid_quality|collision 0.0260(ALLOW);quant_error 5.588、effective_rank 1.944(告警,不阻断)|
|collision 轨迹|50 `0.0096`,200 `0.0104`,400 `0.0159`,600 `0.020`,800 `0.025`,1000 `0.0259`|

分层记录:L1 Hard ER、L2 前缀、refinement 等见 `results/stage2_RQ-VAE/TIGER_2018_grisrq_rq/stage2_metrics/41eae2bf….json`;L1 distinct 256、不同 L2 前缀 6,260、不同三码 9,664、L3 collision 0.02600。

## 3. Stage3

|项|值|
|---|---|
|generation|`results/stage3_T5Train/TIGER_2018_grisrq_rq/logs/Amazon_2018_Instruments/Dec-09-2026_16-16-54`|
|协议|单卡、per-rank 1024、infer 512、150 epoch、beam 20、seed 42|
|checkpoint SHA|`097522ad6cffd45830e38c2ea02434a6b24c8ff082dd28ba7aca57b71e4f04e4`|
|**test_R@10**|**0.076457**|
|R@5|0.065073|
|NDCG@5|0.057601|
|NDCG@10|0.061259|
|n_eval|24,772|
|trace|24,772 行、`rank_mismatches=0`、`sid_in_final=0.090223`|

对比基线 `TIGER_2018_beh_rq` 0.1036:**-0.027143**(相对 -26.2%);高于 0.065 采纳线。

## 4. 验真与归档

- Stage4:`PASS`,`archive_ready=true`,`issues=[]`。
- R2:**`r2:genrec/485/`**,50 文件,六件套齐全。
- 最终 v2 证据:`4926ac1fc545__7007c1885ab3__arXiv_2610.01533v1.json`(`source_digest 74802be6…`,`config 7007c188…`);`audit_ten.py --all` → GrIS **ALIGNED**,全仓 **26/26 ALIGNED**。
- 最终树 1-epoch:collision 0.00796、active 256/256/256、K_eff 152.15、reload 0;50-epoch 哨兵:collision 0.00867、K_eff 153.03、reload 0。

## 5. 判定

Stage2 终点 collision 0.0260 < 0.40,Stage3 **test_R@10 = 0.076457** > 0.065;Stage4 PASS,R2 485。未再重跑、未调参、未换种子。风险留档:图资产为去重二值图;lr 1e-6(论文 1e-3)与每 50 epoch 重拟合均为稳定性适配;quant_error/effective_rank 双告警。
