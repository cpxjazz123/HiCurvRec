## 背景：#922 的 v33 实跑发生 L1 码本坍塌，1,770 不能作为核效果证据

`#922`（v33 单卡 global 4096）结果：

- Stage2 SID：**L1 collision `0.974602`**、L2 `0.344689`、L3 `0.037896`；占用 `252/256/256`；`l1_hard_er 15.2712`。
- Stage3：**1,770 / 24,772**（R@10 `0.07145`），vs `#501` −681。
- 核：`K` min/q50/max/mean `1.1496/2.5345/6.2824/2.7218`，动态范围 `5.465×`。
- SID 准入 `allow=true`（只看 L3 collision 0.0379 < 0.4），**没有拦住 L1 坍塌**。

对比：v28 的动态范围 `4.079×`、`K` max `1.706`，正常；v33 把 `K` 推到 6.28 后，L1 几乎全部落到同一个码（0.9746），导致 SID 退化。因此 `1,770` 是**坍塌结果**，不是“增强型指数核无效”的证据。

## 机制设计：K_geo v34（有界饱和 + L1 守卫）

1. **保留 v33 的 RMS 归一化有符号公式**：
   `Ŝ = S / RMS_edges(S)`，`S = Σ_j w_j sign(c_j) φ_j(d_j)`，`g` 为固定/可学习标量。
2. **有效动态范围显式限幅**（关键修复）：
   - 令 `L = log(K_max)`，`K_max = 1.706`（取 v28 已跑通的核权上界，作为**固定先验**，不按 test 调）；
   - 使用**平滑饱和**：`K = exp( L · tanh( g·Ŝ / L ) )`；
   - 性质：`g=0 → K=1`；`|g·Ŝ|→∞ → K→exp(±L)=K_max^{±1}`；`K∈[1/K_max, K_max]` 有界；
   - 若负曲率使 `Ŝ<0`，则产生 `K<1` 的收缩边；必须报告 `K<1` 占比（v33 为 0）。
3. **L1 坍塌守卫（报告/准入层）**：
   - 官方运行必须在 Stage2 SID 统计中显式报告 **L1/L2/L3 collision**；
   - 定义 `L1_collapse = L1_collision > 0.5`；若为真，该 run 标记为 **collapse / 不计入机制判定**，不得只看 L3 准入；
   - 守卫实现为训练后统计/报告检查即可，不得修改训练核心逻辑。
4. **硬约束不变**：
   - `g=0` 或 `Σ|c_j|=0` → `K≡1` 且与 `graphwedge.build_arrays` 逐位相等；
   - `K>0` 有界、零对角、对称化、无自环；纯流形曲率；`model/*.py` 零改动；无模体分支、无 `K_-*K_+`、无 `#604` 特化。

## 任务（只实施，不训练）

1. 从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v34_rq`；登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA；`model/*.py` 逐字节一致。
2. 实现 v34；目标构造沿用 #918 管线（不改）。
3. 报告：
   - `RMS(S)`、`Ŝ` 分位数、`K` min/q50/max/mean、动态范围；
   - `K<1` 占比；`K_max=1.706` 的确定依据（来自 v28 已跑通上界，固定先验）；
   - 与 v28 / v33 核权分布对比；预测 L1 collision 是否应低于 0.5（仅预测，不训练）。
4. 单测：
   - 零曲率逐位等价；饱和界 `K∈[1/K_max,K_max]`；`g→0` 连续性；`Ŝ` 正负两侧；
   - 正定有界、去自环、`gradcheck`、零权重、同度拓扑；
   - 5+ 变异检出；CPU gloo DDP `world=4` + 单卡 CUDA smoke；
   - **L1 守卫单测**：给定 L1 collision >0.5 的合成统计，守卫必须判 collapse。
5. **严禁** Stage2/SID 准入/Stage3/Stage4。

## 关闭条件

实现 + 单测/smoke + 动态范围/守卫报告齐全即可关闭；关闭后由定时任务白盒审查，零缺陷且 `K_max=1.706` 饱和生效，才签发第二段单卡 `global=4096` 实跑。

## 备注

- `#922` 的 `completion_receipt.json` 把 `world_size` 写成 `4`（取 `gpu_probe.required`），而 trainer 权威记录是 `world_size=1, single_card=true, accum=4, global=4096`；这是报告字段缺陷，已记录，不影响训练/产物。
- 继续暂停横向迁移，先完成 graphwedge v34。
