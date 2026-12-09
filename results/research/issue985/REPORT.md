# Issue #985 LAMIA 单次完整 Stage2/Stage3 报告

日期:2026-12-09。ARM `TIGER_2018_lamia_rq`;锁定提交 `3feac6349859`;config `c9f84367996d…`。单次运行,未调参、未多种子、未重跑。

## 0. 预算与导出说明

- config 的 `EPOCHS=80` 是 #982/#984 的诊断预算;#985 要求 1000 epoch,`run_det.py --epochs 1000` 仅在运行期覆盖 `EPOCHS`,其余配置/机制字节不变;`run.json` 同时记录 config SHA 与 1000 epoch。
- Stage3 的 dataset 拒绝 3 码重复;LAMIA 的 3 个 facet 码存在重复,按框架 `_extend_collisions` 在导出侧追加第 4 个碰撞计数器(不是新 facet,不参与 palette/KMeans)。原始 3 码 SID `c0a6d5c9…`;扩展 4 码 SID **`60d324488b7f…`**(9,922 唯一)。

## 1. Phase A(2×10 epoch,run_det)

| run | first_batch | init | epoch-loss | SID |
|---|---|---|---|---|
| r1 | `a98f6fed…` | `dca05e6c…` | `dfbfab6c…` | `9a7747c1…` |
| r2 | 同 | 同 | 同 | 同 |

四字段逐位一致,**PASS**。

## 2. Stage2(1000 epoch,单卡)

- `run_det` 严格模式;1000 epoch,单卡 batch 4096,3 步/epoch,seed 42;wall 54.4 s。
- 原始 3 码 SID `c0a6d5c9…`;checkpoint `04cf0e9a…`;重载 **0/9,922**。
- 原始 collision **0.234630**;占用 `[256,256,256]`;语义 facet active 256/256(`K_eff` 115.93/117.46),协同 facet active 256(`K_eff` 58.88);`sigma2` 1.65e-4/1.57e-4/1.84e-2。
- 扩展 4 码 SID `60d32448…`,9,922 唯一;分层记录 L1 Hard ER 10.6023、L3 collision 0.234630。
- 不可变 run `stage2_rebind_60d324488b7f`(复制权重/provenance;无重训、无重导出);Stage3 使用其 SID/checkpoint。
- `determinism`(run_det):first_batch `a98f6fed…`、init `dca05e6c…`、epoch-loss `509d23db…`、raw SID `c0a6d5c9…`;`deterministic_algorithms=true`、TF32 off。

## 3. Stage3(确定性模式)

- 标记 `results/stage3_T5Train/TIGER_2018_lamia_rq/DETERMINISTIC`;生成 `Dec-09-2026_21-59-39`。
- 单卡、per-rank batch 1024、infer 512、150 epoch、seed 42、beam 20;`stage3_completed_epochs=150`;checkpoint `6525e5e4…`。
- **test_R@10 = 0.065719**;R@5 0.053932;NDCG@5 0.045386;NDCG@10 0.049174;`n_eval=24,772`。
- 高于 0.065 采纳线,低于基线 0.1036(-0.037881,相对 -36.6%)。
- 同轮 in-test trace:24,772 行、`rank_mismatches=0`;npz/manifest/派生表齐全,无事后重放。

## 4. Stage4 / R2

- `stage4_audit`(`audit_20261209T114231Z.json`):**PASS**,`archive_ready=true`,0 issues。
- R2:**`r2:genrec/495/`**(42 文件,六件套齐全)。

## 5. 机制证据

`3feac6349859__c9f84367996d__arXiv_2409.07276v3.json` 保持 **ALIGNED**(Phase A/80-epoch 已记录);`audit_ten.py --all` **29/29 ALIGNED**。本 Issue 未改机制、未调参。

## 6. 结论

LAMIA 完成一次 1000-epoch Stage2 + 确定性 Stage3;Stage4 PASS、R2 495。collision 0.2346(<0.40),无 facet/KMeans 坍缩。未重跑、未换种子、未做消融。
