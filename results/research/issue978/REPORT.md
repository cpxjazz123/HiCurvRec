# Issue #978 PRQ-KMeans 完整拟合/导出与冻结 Stage3 报告

日期:2026-12-09。ARM `TIGER_2018_prq_rq`,候选提交 `3514cbad2ea3`,配置 `75e3c1fb6600…`。

## 1. 拟合与导出(post-hoc,无梯度 Stage2)

- 数据:`stage1_GeneEmbedding/output_2018/sentence_t5.npy`(9,922×768);PCA 768→32(`random_state=42`)后做 PRQ-KMeans:k=2、β=15、25 次迭代/层、3×256×32、seed 42。
- 一次全量拟合;`item_sids.json` SHA-256 `e0fbb298677a…`;checkpoint SHA-256 `96477447513f…`;导出核对 `tokens_match=True`,差异 **0/9,922**。
- 诊断:collision **0.054324**;逐层 active `[256,256,256]`;perplexity `[237.588,250.537,253.884]`;O_pi `[0.01032,0.00987,0.01293]`;K_eff `[96.935,101.359,77.351]`。
- 投影恒等式:逐层 `max|v·c|=6.4e-16`,闭式解误差 0,残差范数 1.0,全局均值正交误差 3.25e-8。
- 重载复算:0/9,922;`fit`/`export` 分离,无 decoder、无重建损失、无梯度训练(**本 Issue 明确不跑梯度 Stage2**)。
- 层记录:`results/stage2_RQ-VAE/TIGER_2018_prq_rq/stage2_metrics/e0fbb298677a….json`(L1 Hard ER 20.506、L3 collision 0.054324、L4 0、占用 256³)。
- 不可变 run:`stage2_rebind_e0fbb298677a`(来源快照 = 候选提交;rebind 只复制权重/加 provenance,不重训、不重导出);Stage3 使用其 `item_sids.json` 与 `rqvae_best.pth`。

## 2. Stage3

- 协议:150 epochs、beam 20、seed 42;单卡、train batch 1024、infer 512(与参考 `a0780aa6…`/global 4096 的单卡口径差异如实记录);`stage3_world_size=1`、`stage3_completed_epochs=150`。
- 生成 `Dec-09-2026_18-53-22`;`stage3_checkpoint_sha256` `9575981c…`;`n_eval=24,772`。
- **test_R@10 = 0.077749**;R@5 0.063822;NDCG@5 0.054537;NDCG@10 0.058991。高于 0.065 采纳线,低于冻结基线 0.1036(-0.025851,相对 -24.95%)。
- 同轮 in-test trace:`decode_trace.npz`、4.8 MB 派生表、manifest;24,772 行、`rank_mismatches=0`、`r10` 与 `test_final` 一致;无事后重放。
- Stage4 audit:`verdict=PASS`,`archive_ready=true`,0 issues。
- R2:`r2:genrec/490/`(37 文件,六件套齐全;SHA-256 台账 `results/research/issue139/r2_ledger.json`)。

## 3. 结论

机制在真实 post-hoc fit/export 与冻结 Stage3 路径上完成一次运行;v2 对齐证据保持 **ALIGNED**。Stage3 R@10 0.077749 过采纳线,未调参、未多种子、未重跑。
