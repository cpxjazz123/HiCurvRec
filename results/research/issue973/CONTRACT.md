# Issue #973 CONTRACT — 纯 TIGER base_rq 单卡校准(3 次)

- issue: #973,body sha256 `2b069fa4257f2d720d3d31175aac2308148d7e4160f86c4e2d6d7e2df356b0f0`
- 基线 Git SHA:`c9c98da9cfc12fe126364cb8189dba35d2eaeb82`
- INFRA_MODE: FROZEN;未改机制/模型/损失。

## 历史协议核对(不猜)

| 字段 | 归档值 |
|---|---|
| run | `stage2_d53fd9d9f0424bf7aa96268ca69b4f39` |
| `world_size` | **1** |
| `batch_size_per_rank` | **4096** |
| `total_batch_size` | **4096** |
| epochs / seed | 1000 / 42 |
| Stage3 generation | `Nov-29-2026_17-30-44`,R@10 `0.08449055`,2,093 hits |

**Issue 背景"2,093 是四卡"与归档不符**:历史 `train_start` 明确 `world_size=1`、micro-batch 4096。
因此本轮采用与之**完全一致**的单卡协议(micro 4096 × accum 1 → global 4096),而不是 1024×4;
后者 global 相同但 micro-batch 不同。特此记录。

## 验收清单

| # | 判据 | 阈值 | 证据 |
|---|---|---|---|
| C1 | 从冻结 baseline 复制 | 仅 `ARM_NAME` | `ADAPTER_DIFF.diff`(12 行) |
| C2 | `model/*.py` 逐字节一致 | 4/4 | manifest |
| C3 | Stage2 单卡 3 次 | global 4096 | `stage2_start` |
| C4 | SID 准入 + 容量守卫 | `allow=true` / 规范 guard | 日志 |
| C5 | Stage3 单卡 150/beam20/trace ×3 | — | `stage3_start` |
| C6 | Stage4/R2 ×3 | PASS + 上传 | `stage4_audit` |
| C7 | ref/S | max / max+30 | `CALIBRATION.json` |
