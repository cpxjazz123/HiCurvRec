# Issue #922 CONTRACT — K_geo v33 第二段(单卡 Stage2/3/4)

- Issue: #922(body sha256 `e730c8ec…`)
- 锁定实施 SHA:`c1cb2bb74022`(`f6dbc0e8707f` 仅记录 push/close)
- INFRA_MODE: **FROZEN** + 明确授权的梯度累积 plumbing(不改核心机制/`model/*.py`/核公式)
- 训练: Stage2 1000 epochs;Stage3 150 epochs;Stage4 审计;R2 归档
- 单卡:`world_size=1`,micro-batch 1024,accum 4 → global 4096;seed 42

## 验收清单(原 Issue 逐条)

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | Stage2 单卡 global 4096 | 1000 epochs, seed 42 | stage0_2018 | MCP `stage2_start`;日志 `global_batch=4096` |
| C2 | SID 产物 | SID sha、三层碰撞率、逐层占用、P/N/C、`l1_hard_er` 非 null、`entropy_bits`、核权 min/q50/max/mean | v33 树 | 结果目录 + 分析脚本 |
| C3 | SID 准入闸门 | `allow` 与数值;拒绝即停 | item_sids.json | `stage3_start` 机器闸门 |
| C4 | Stage3 单卡 | per-rank 1024,150 epochs,seed 42,beam 20,同轮 trace | test_final | `stage3_start` |
| C5 | Stage4 | `verdict=PASS`,`archive_ready=true`,`issues=[]`,R2 归档 | Stage3 产物 | `stage4_audit` + `upload_stage3.py` |
| C6 | 报告 | 24,772 行 Recall@10、配对差/行级互换、L1/L2/L3/full-SID 首失、条件 L2\|L1、L3\|L2、`er`、零命中占比、对照 2451/2573/2610/2611/2093/2550/2566 | test_final/predictions | 分析脚本 |
| C7 | 核权分布 + `K<1` 占比 | 记录(本轮只检验增强型) | v33 identity | 结果 |
| C8 | 禁止项 | 无核心机制改动、无双核/模体分支/`#604`、无 beh、无重复/多 seed/消融 | — | 审计 |

## 判定

- hits ≥2,610 → 追平 #579,可锁定为统一公式并横向迁移;
- 2,573<hits<2,610 → 高于 v28,第一段 v34 迭代;
- ≤2,573 → 负结果,回第一段设计 v34;
- 训练/流程缺陷(批大小错配、缺绑定、单卡降级未记录)→ 新修复 Issue。
