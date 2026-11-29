## 目标与依据

在 2018 迭代基线（`baseline/TIGER_2018_beh_rq`，欧氏行为对比，Stage3 test_R@10 0.1036，SID 碰撞 0.0462）之上，检验"不同 graphlet 类型需要不同几何偏置"：按商品的 3 节点有向结构类（三角形闭合 / wedge / 链）给每个商品分配不同的曲率 κ_role，几何通过 **Sinkhorn 对齐代价矩阵**进入模型（而非行为对比损失），构成 E×H 混合几何。依据：#178/#291 已证曲率放在对比项里为负；#290 证 L1 分区由 Sinkhorn 分配与数据顺序决定——把几何偏置放到分配器是唯一未被检验的合法落点。

## 唯一机制改动

- 每个商品 i 的结构角色 role(i) 由 2018 训练图的三节点有向结构类确定（闭合三角形 / 开放 wedge / 链）。
- 角色-曲率映射为常量（可推导、不可调）：triangle κ=1.0（强双曲）、wedge κ=0.5、chain κ=KAPPA_FLOOR=1e-3（欧氏极限）。
- 商品对 (i,j) 的曲率 κ_ij = sqrt(κ_role(i)·κ_role(j))，Sinkhorn 的代价矩阵用既有 `model/r48k_geometry.behaviour_distances` 的 asinh 距离（同 #178 的实现，已测试），其余（编码器、码本、Sinkhorn 规则、行为对比、温度、预算、seed、1000 epoch）全部冻结。
- 角色表离线构建并冻结为 `results/research/issue292/roles_2018.npz`（含逐商品角色、计数、覆盖率、哈希）。

## 对照与判定

- 对照 = 迭代基线 `baseline/TIGER_2018_beh_rq`（同数据、同 seed、同预算、同评估器，单次运行）。
- 主判定：Stage3 `test_R@10 > 0.1036`（配对基线）；采纳下限仍为 CLAUDE.md §25 的 `> 0.065`。
- SID 记录：碰撞率、L1/L2/L3 结构（§63 口径）作为诊断。
- 只跑一次；不换 seed；不做消融；只使用 2018 数据集。

## 交付

`results/research/issue292/`：CONTRACT、DIAGNOSIS、角色表、候选树源码哈希、SID sha、Stage2/Stage3 指标、VERDICT。完成可比评估后按结果结案。

