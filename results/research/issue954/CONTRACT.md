# Issue #954 CONTRACT — graphrecip K_geo v35 第二段(单卡 Stage2/3/4 + 容量守卫)

- Issue: #954(body sha256 `7e24eb2f…`)
- 锁定实施 SHA:`95b1d62c96dc`(`4b509d80cbaf` 仅记录)
- INFRA_MODE: FROZEN + 明确授权的梯度累积 plumbing
- 训练: Stage2 1000 epochs;Stage3 150 epochs;Stage4;R2
- 单卡:`world_size=1`,micro-batch 1024,accum 4 → global 4096;seed 42
- 判定线:**`S_single(graphrecip)=2,122`**,`baseline_ref_single=2,092`

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | Stage2 单卡 global 4096 | 1000 epochs,seed 42 | 日志 |
| C2 | SID + L1/L2/L3、L1_unique、占用、P/N/C、er、entropy、核权 | 齐全 | `STAGE2_METRICS.json` |
| C3 | 容量守卫 | L1_norm + 判定 | `l1_guard_capacity.py` |
| C4 | SID 准入 | allow 与数值 | `stage3_start` |
| C5 | Stage3 单卡 | 150 epochs,beam 20,同轮 trace | `stage3_start` |
| C6 | Stage4 | PASS,archive_ready,issues=[] | `stage4_audit` |
| C7 | R2 | 六件套 | `upload_stage3.py` |
| C8 | 报告 | 24,772 行/配对/首失/条件/er/零命中/对照 2,092/2,122/2,289/2,282/2,132/2,093/2,550/2,566 + 核权/L1_norm + lineage 说明 | `STAGE3_ANALYSIS.json` |
| C9 | 禁止项 | 无核心机制改动/双核/模体分支/#604/beh/重复/v23 复制 | 审计 |

## 判定

- 守卫 OK:`≥2,122` 达标;`2,092–2,122` 部分提升;`<2,092` 负结果。
- 守卫 COLLAPSE:不计入机制判定。
