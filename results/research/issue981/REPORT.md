# Issue #981 FlexCode 单次完整 Stage2 / Stage3 报告

日期:2026-12-09。ARM `TIGER_2018_flexcode_rq`;候选提交 `10a204522eaa`;config SHA-256 `3288fc1c076d…`。单次运行,未调参、未多种子、未重跑。

## 0. 预算口径说明

锁定 config `3288fc1c076d` 中的 `EPOCHS=80` 是 #980 的**诊断预算**;#981 要求正式 1000 epoch。`results/research/issue981/formal_stage2.py` 仅把运行期 `EPOCHS` 设为 1000,其余配置字节与机制常数不变;`train_start` 同时记录 `config_sha256=3288fc…` 与 `epochs=1000`。这是本 Issue 唯一的预算口径偏差,特此记录。

## 1. Stage2(1000 epoch,单卡)

- 数据:Amazon-2018 Instruments;单卡 batch 4096,3 步/epoch,seed 42,AdamW,50 步 warmup + linear 到 0.2。
- 运行:~475 s;`results/stage2_RQ-VAE/TIGER_2018_flexcode_rq/`。
- SID SHA-256 **`9d0fbec76f…`**;checkpoint SHA-256 **`2639b577745c…`**;重载复算差异 **0/9,922**;导出 manifest `tokens_match=true`。
- 混合 SID:**collision 0.042935**;占用 `[256,256,255]`;`raw_unique=9,496`。
- 两分支逐层占用/`K_eff`:
  - 语义:245/249/256;`K_eff` 51.82/30.55/22.06;perplexity 172.93/199.72/233.49。
  - 协同:256/256/256;`K_eff` 26.54/16.92/16.62;perplexity 231.42/247.15/244.83。
- `g` 分布:min 0.1824,max 0.9513,mean 0.6026;直方图(0→1,10 桶)`[0,9,47,306,1689,2915,2811,1630,477,38]`。
- 预算拆分:`L_CF=0/1/2` 计数 **130/6,841/2,951**;`L_SEM=3/2/1` 计数 **130/6,841/2,951**;token 顺序 **CF 前缀 + SEM 前缀**。
- 分层记录:L1 Hard ER **15.1362**、L3 collision **0.042935**、不同三码 9,496;记录 `results/stage2_RQ-VAE/TIGER_2018_flexcode_rq/stage2_metrics/9d0fbec76f….json`。
- 由直接结果重建不可变 run `stage2_rebind_9d0fbec76fae`(仅复制权重/加 provenance,不重训、不重导出)。

## 2. Stage3(冻结协议)

- `Dec-09-2026_20-01-09`;单卡、per-rank batch 1024、infer 512、150 epoch、seed 42、beam 20;`stage3_completed_epochs=150`;checkpoint SHA-256 `eaa4769de75e…`。
- **test_R@10 = 0.075085**;R@5 0.063539;NDCG@5 0.055139;NDCG@10 0.058862;`n_eval=24,772`。
- 同轮 in-test trace:24,772 行、`rank_mismatches=0`、`r10` 与 `test_final` 一致;`decode_trace.npz`/manifest/派生表齐全,无事后重放。
- 高于 0.065 采纳线,低于冻结基线 0.1036(-0.028515,相对 -27.5%)。

## 3. Stage4 / R2

- `stage4_audit`(报告 `results/research/stage4/audits/audit_20261209T093027Z.json`):**PASS**,`archive_ready=true`,0 issues。
- R2:**`r2:genrec/491/`**(41 文件,六件套齐全;台账 `results/research/issue139/r2_ledger.json`)。

## 4. 机制对齐

公开证据未改动:`10a204522eaa__3288fc1c076d__arXiv_2511.20673v1.json` 保持 **ALIGNED**;`audit_ten.py --all` **28/28 ALIGNED**。本 Issue 未改机制代码、未调参。

## 5. 结论

FlexCode 完成一次 1000-epoch Stage2 + 冻结 Stage3 实跑;Stage4 PASS、R2 491 归档。无码本坍缩(最小 `K_eff` 16.62,活跃码 245–256)。未重跑、未换种子、未做消融。
