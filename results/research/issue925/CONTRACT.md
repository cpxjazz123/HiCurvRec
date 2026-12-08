# Issue #925 CONTRACT — K_geo v35 第二段(单卡 Stage2/3/4 + L1 守卫)

- Issue: #925(body sha256 `f4406a1b…`)
- 锁定实施 SHA:`f300cdbc1b33`(`6c551ad14af8` 仅记录 push/close)
- INFRA_MODE: FROZEN + 明确授权的梯度累积 plumbing(不改核心机制/`model/*.py`/核公式)
- 训练: Stage2 1000 epochs;Stage3 150 epochs;Stage4;R2
- 单卡:`world_size=1`,micro-batch 1024,accum 4 → global 4096;seed 42
- L1 守卫:`L1_collision>0.5` → `COLLAPSE` / `counts_for_mechanism=false`,不计入机制判定

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | Stage2 单卡 global 4096 | 1000 epochs, seed 42 | MCP `stage2_start`;日志 `global_batch=4096` |
| C2 | SID 产物 + L1/L2/L3 collision + 占用 + P/N/C + `l1_hard_er` + entropy + 核权 | 齐全 | 结果目录 + `stage2_metrics` |
| C3 | L1 守卫 | `L1>0.5` → collapse;否则 OK | `l1_guard.py` |
| C4 | SID 准入 | `allow` 与数值;拒绝即停 | `stage3_start` |
| C5 | Stage3 单卡 | per-rank 1024,150 epochs,seed 42,beam 20,同轮 trace | `stage3_start` |
| C6 | Stage4 | `verdict=PASS`,`archive_ready=true`,`issues=[]`,R2 | `stage4_audit` + upload |
| C7 | 报告 | 24,772 行 Recall、配对差/互换、首失、条件、`er`、零命中、对照、核权、`K<1`、L1 守卫 | `STAGE3_ANALYSIS.json` |
| C8 | 禁止项 | 无核心机制改动/双核/模体分支/`#604`/beh/重复运行 | 审计 |

## 判定

- 未 collapse:`≥2,610` 追平 #579;`2,573<hits<2,610` 高于 v28 → v36;`≤2,573` 负结果 → v36。
- 触发 collapse:记录,不进入机制判定,v36 先解决稳定性。
