# Issue #951 CONTRACT — graphm3 K_geo v34 第二段(单卡 Stage2/3/4 + 容量守卫)

- Issue: #951(body sha256 `68e805f0…`)
- 锁定实施 SHA:`c2b4f9462dde`(`bf9b49de51ee` 仅记录)
- INFRA_MODE: FROZEN + 明确授权的梯度累积 plumbing
- 训练: Stage2 1000 epochs;Stage3 150 epochs;Stage4;R2
- 单卡:`world_size=1`,micro-batch 1024,accum 4 → global 4096;seed 42
- 判定线:**`S_single(graphm3)=1,902`**,`baseline_ref_single=1,872`,v33=1,888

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
| C8 | 报告 | 24,772 行/配对/首失/条件/er/零命中/对照 1,872/1,902/1,888/2,414/2,468/2,366/2,093/2,550/2,566 + L2 条件存活 + 核权/L1_norm | `STAGE3_ANALYSIS.json` |
| C9 | 禁止项 | 无核心机制改动/双核/模体分支/#604/beh/重复/v23 复制 | 审计 |

## 判定

- 守卫 OK:`≥1,902` 达标;`1,888–1,902` 部分提升;`<1,888` 负结果。
- 守卫 COLLAPSE:不计入机制判定。
