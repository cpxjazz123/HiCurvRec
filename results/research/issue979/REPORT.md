# Issue #979 PRQ-KMeans 重新授权报告

日期:2026-12-09。ARM `TIGER_2018_prq_rq`;候选提交 `3514cbad2ea3`;config `75e3c1fb6600…`。本 Issue 与 `#978` 是**同一锁定版本**的重发授权。

## 0. 关于"上一授权未产运行记录"

`#979` 创建于 `2026-12-09T07:54:57Z`。同版本的 `#978` 运行在其后完成并落盘:
- 拟合/导出:`results/stage2_RQ-VAE/TIGER_2018_prq_rq/`、`results/research/issue978/fit_record.json`;
- 不可变 run:`results/stage2_RQ-VAE/_runs/stage2_rebind_e0fbb298677a/TIGER_2018_prq_rq/`;
- Stage3:`results/stage3_T5Train/TIGER_2018_prq_rq/logs/Amazon_2018_Instruments/Dec-09-2026_18-53-22/`;
- Stage4:`results/research/stage4/audits/audit_20261209T081832Z.json`(PRQ `PASS`);
- R2:`results/research/issue139/r2_ledger.json` 编号 `490`。

因此本 Issue 直接引用该运行记录。按"严禁重跑"约束,未对同一固定版本再执行第二次拟合/Stage3。

## 1. 拟合/导出(post-hoc,无梯度 Stage2)

命令(实际执行):
```
cd stage2_RQ-VAE/reproduce/TIGER_2018_prq_rq && \
  /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 train_rqvae.py
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m \
  tools.research.stage2.export_check --sid results/stage2_RQ-VAE/TIGER_2018_prq_rq/item_sids.json
```

- 数据 9,922×768;PCA 768→32(`random_state=42`);k=2、β=15、25 迭代/层、3×256×32、seed 42;一次全量拟合。
- `item_sids.json` SHA-256 `e0fbb298677a…`;checkpoint `96477447513f…`;`tokens_match=True`,差异 **0/9,922**;重载 **0/9,922**。
- collision **0.054324**;active `[256,256,256]`;perplexity 237.588/250.537/253.884;`O_pi` 0.01032/0.00987/0.01293;`K_eff` **96.935/101.359/77.351**。
- 投影恒等式:逐层 `max|v·c|=6.4e-16`、闭式解误差 0、残差范数 1.0、全局均值正交误差 3.25e-8。
- 不可变 run `stage2_rebind_e0fbb298677a`:仅复制权重/加 provenance,不重训、不重导出。
- `parameter_alignment`:**N/A**——post-hoc 聚类,无 decoder、重建损失、优化器或 epoch 参数更新;本 Issue 不运行梯度 Stage2。

## 2. Stage3

命令:
```
mcp__stage3_start results/stage2_RQ-VAE/_runs/stage2_rebind_e0fbb298677a/TIGER_2018_prq_rq/result/item_sids.json
```

- 生成 `Dec-09-2026_18-53-22`;单卡、per-rank batch 1024、infer 512、150 epoch、seed 42、beam 20;`stage3_world_size=1`、`stage3_completed_epochs=150`;checkpoint `9575981c…`。
- 参考原协议 `a0780aa6…` / `batch_size=4096`:本次为单卡 per-rank 1024,global 1024(单卡),与四卡/参考 global 4096 的偏差在此明确记录。
- **test_R@10 = 0.077749**;R@5 0.063822;NDCG@5 0.054537;NDCG@10 0.058991;`n_eval=24,772`。
- 同轮 trace:24,772 行、`rank_mismatches=0`、`decode_trace.npz` / manifest / 派生表齐全,无事后重放。

## 3. Stage4 / R2

- `stage4_audit`:`TIGER_2018_prq_rq` **PASS**,`archive_ready=true`,0 issues(审计文件 `results/research/stage4/audits/audit_20261209T081832Z.json`)。
- R2:`r2:genrec/490/`(37 文件,六件套:源码、item_sids、checkpoint、recall、decode_trace.npz、decode_trace_table.csv)。

## 4. 结论

固定版本完成一次 post-hoc 拟合/导出与冻结 Stage3;R@10 0.077749 高于 0.065 采纳线、低于基线 0.1036。Stage4 PASS、R2 490 已归档,机制对齐仍为 **ALIGNED**(`audit_ten.py --all` 27/27)。未调参、未多种子、未重跑。完整细节见 `results/research/issue978/REPORT.md`。
