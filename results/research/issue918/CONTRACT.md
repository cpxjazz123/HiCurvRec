# Issue #918 CONTRACT — K_geo v31 机制实施(第一段,禁训)

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #918 |
| 标题 | 【图结构监督迭代】第一段:K_geo v31 机制实施(禁训)— 白盒对齐 #579 目标构造差异(0.281)并保留统一曲率核 |
| 正文 sha256 | `543e45e61220661c23d647a489e387a6921ae178e6fc97b1d1520fc4fa27b415` |
| 复制起点 | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` |
| 对比目标 | #579 `results/research/issue579/graphwedge_riccisigned_v3_coords.npz` |
| 冻结时间 | 2026-12-08(本地 +11) |

## 1. 模式与授权

- `INFRA_MODE = FROZEN`;本段**只做实现/诊断/单测/smoke**,严禁 Stage2/SID/Stage3/Stage4。
- 新树:`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v31_rq`;`model/*.py` 与冻结基线逐字节一致。

## 2. 验收清单

| # | 要求 | 判据 |
|---|---|---|
| C1 | 白盒诊断 | `TARGET_DIFF.md`:逐项定位 0.281(v28 vs #579),给出数值影响与"必须对齐/允许保留" |
| C2 | 实现 v31 | 保留 v28 `score/caps/amplitude/kernel_value/weighted_adjacency` 不变;只改被诊断的构造步骤;零曲率 `K≡1` 逐位等价 |
| C3 | 硬约束 | 纯流形 `c/g`;`K>0` 有界、零对角、对称;无模体分支/双核/`#604` 头 |
| C4 | 登记 | 基线 SHA、复制清单、逐文件 SHA、机制 diff、冻结输入;v31 vs #579 目标差(应 << 0.281)与核权 min/q50/max/mean |
| C5 | 单测/smoke | 零曲率逐位、全正/混合、去自环、同度对照、gradcheck 非零、零权重;**CPU gloo DDP world=4 + 单卡 CUDA smoke**;变异测试 ≥5 全检出 |

## 3. 判定

若 0.281 来自 #579 的模体特化双核 → 记录原因、不做模体分支,并在核侧提出不违反硬约束的 v31 方案;
关闭条件以实现+全部单测/smoke+TARGET_DIFF 齐全为准。
