## 背景：核强度不是 m4 负迁移的主因，需对齐 v20 的目标/核形状

`graphm4` 的证据：

| 版本 | 核范围 | 命中 | 相对 baseline 2,306 |
|---|---:|---:|---:|
| v20 `#828` | 1.2480× | **2,372** | +66 |
| v28 `#928` | 1.5794× | 1,824 | −482 |
| v29 `#930` | 1.3665× | 1,940 | −366 |
| v31 `#934` | 1.2908× | **1,925** | −381 |

v31 的核范围已经压到 1.2908×（距 v20 仅 3.43%），但仍比 v20 低 447。因此**核强度不是主因**；差异更可能在**目标构造或核形状**（caps 基函数、amplitude、weighted_adjacency 的细节）。

## 任务（白盒诊断 + 实施，不训练）

1. **对齐诊断**：
   - 读取 v20 `#828` 的候选树与目标（`results/research/issue828/...`、`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq`）；
   - 与 v31 `TIGER_2018_graphm4_geokernel_v31_rq` 逐项对比：
     - 目标坐标（Procrustes 距离、逐维统计、valid 掩码、归一化）；
     - 核公式（caps 基函数、amplitude、`weighted_adjacency`、gain 使用方式）；
     - 标定输入（curvatures、block_scales、gain）；
   - 产出一份 `V20_VS_V31.md`，明确列出“v20 有而 v31 没有”的具体项与数值影响。
2. **实施 v32**：
   - 在不引入双核 `K_-*K_+`、模体分支、`#604` 特化、图曲率的前提下，把 v31 的目标/核形状对齐到 v20（允许改 caps 基函数、amplitude、目标构造细节）；
   - 若 v20 依赖了上述禁止项，记录并给出最接近的允许等价物；
   - 保持 `g=0`/零曲率 → `K≡1` 且与 `graphm4.build_arrays` 逐位相等。
3. **登记**：基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA；`model/*.py` 逐字节一致；候选目录 `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v32_rq`，从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq` 逐文件复制。
4. **单测**：
   - 零曲率逐位等价；正定有界；去自环；`gradcheck`；零权重；同度拓扑；
   - 5+ 变异检出；CPU gloo DDP `world=4` + 单卡 CUDA smoke；
   - 容量感知 L1 守卫沿用。
5. **严禁** Stage2/SID 准入/Stage3/Stage4。

## 关闭条件

`V20_VS_V31.md` + v32 实现 + 单测/smoke 齐全；目标与 v20 的 Procrustes 距离应显著缩小（目标 <0.05，或在报告中解释为何不可达）；关闭后白盒审查，零缺陷才签发第二段单卡 `global=4096` 实跑 graphm4 v32。

## 备注

- 这是诊断优先的 Issue：先找“v20 与 v31 到底差在哪”，再实现，不盲目再调 p。
- 继续暂停 graphm3/graphrecip，先解决 graphm4。
