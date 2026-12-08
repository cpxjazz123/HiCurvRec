## 背景：v28 从 graphwedge 迁移到 graphm4 严重负迁移

- `graphwedge` v28 `#901` = **2,573**（+122），已锁定。
- `graphm4` v28 `#928` = **1,824**（相对 `baseline_ref 2,306` **−482**；相对 v20 `2,372` −548），容量守卫 OK（`L1_norm=0.02734`、`L1_unique=249`），不是坍塌。
- 核权：m4 `K` min/q50/max/mean `0.792879/1.0/1.252257/1.015103`，范围 `1.579×`，`K<1=0.5`；wedge 范围 `4.079×`。
- 标定 gain：wedge `0.40509`、m4 `0.11638`。

**诊断假设**：v28 的 caps 是**固定基数 2.0/2.5**（`caps=(2.0+0.5*tanh(aniso), 2.0+1.5*nm)`），与曲率幅值/gain 无关。m4 的 gain 只有 wedge 的 29%，但 caps 仍从 2.0 起，导致近零曲率网格被过度加权 → 负迁移。v20（2,372）在 m4 上的核更弱，支持这一点。

## 机制设计：K_geo v29（gain-adaptive caps）

1. 保持 v28 的核结构（`score/caps/amplitude/kernel_value/weighted_adjacency`）不变，仅把 caps 的**固定基数 2.0/2.5** 改为**随 gain 缩放**：
   - `cap_1 = 1 + a · g`，`a = (2.0 − 1) / 0.40509 = 2.4687`；
   - `cap_2 = 1 + b · g`，`b = (2.5 − 1) / 0.40509 = 3.7030`；
   - 其中 `g` 是该模体的流形标定 gain（m4 `0.11638`、wedge `0.40509`），非图曲率、非 test 调参；
   - 这样 wedge 上 `cap_1≈2.0`、`cap_2≈2.5`（复现 v28），m4 上 `cap_1≈1.287`、`cap_2≈1.431`（显著减弱）。
2. `g=0` 或 `Σ|c|=0` → `cap_1=cap_2=1` → `K≡1`，与 `graphm4.build_arrays` 逐位相等。
3. `K>0` 有界、零对角、对称化、无自环；纯流形曲率；`model/*.py` 零改动；无模体分支、无双核、无 `#604` 特化。

## 任务（只实施，不训练）

1. 从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v29_rq`；登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA；`model/*.py` 逐字节一致。
2. 实现 v29；目标构造沿用 v28 管线。
3. 报告：
   - m4 的 `g`、`cap_1/cap_2`、`K` min/q50/max/mean、范围、`K<1` 占比；
   - wedge 复现校验：用 wedge 的 `g=0.40509` 计算 `cap_1/cap_2`，必须与 2.0/2.5 误差 `<1e-6`；
   - 与 v28（m4 1.579×）和 v20 的核权对比。
4. 单测：
   - 零曲率逐位等价；`g→0` 连续；caps 单调随 g；
   - 正定有界、去自环、`gradcheck`、零权重、同度拓扑；
   - 5+ 变异检出；CPU gloo DDP `world=4` + 单卡 CUDA smoke；
   - 容量感知 L1 守卫沿用（`L1_norm` / `L1_unique`）。
5. **严禁** Stage2/SID 准入/Stage3/Stage4。

## 关闭条件

实现 + 单测/smoke + caps/核权报告齐全；关闭后白盒审查，零缺陷且 wedge 复现误差 <1e-6，才签发第二段单卡 `global=4096` 实跑 graphm4 v29。

## 备注

- v28 在 graphm4 的 1,824 是**真实负迁移**，不是坍塌；本次不重复运行 v28。
- 继续暂停 graphm3/graphrecip，先解决 graphm4 的 v29 迁移。
