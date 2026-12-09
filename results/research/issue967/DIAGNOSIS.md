# Issue #967 DIAGNOSIS — graphffl v38 目标与门控 L2 监督

## 1. 目标(与 v37 一致)

| 项 | v38 | 说明 |
|---|---|---|
| target sha | `f118c2265b566c81b7b1f948e3d3a458bdd5026f5b770393de1ed4ebb2b8946a` | 与 v37 **完全相同** |
| target digest | `ab0bdd0293c01b017cd7b51701c9b16d3a81bdb93be9b1c8e997618c777b0b3b` | 与 v37 相同 |
| valid / motif edges / asymmetric edges | `6883 / 71310 / 135104` | 有向 FFL 核 |
| gain | `0.19803038547465807` | 固定标量,非学习 |
| 有效权重 abs/norm/local | `0.0 / 0.5 / 1.0` | ffl 标定下 v9 形状 |
| 核 min/q25/q50/q75/max/mean | `0.820345/0.842545/0.949840/1.080427/1.195005/0.965694` | 与 v23 逐位级一致 |
| enhanced / damped | `0.410630 / 0.589370` | `K<1` 占 58.94% |

| 对照 | Procrustes | 备注 |
|---|---:|---|
| v38 vs v37 | `1.463e-15` | raw 最大差 `0.0`;sha 相同 |
| v38 vs v23 | `6.344e-05` | ≤ `6.344e-05`,关闭条件满足 |

零曲率 `g=0`:调用冻结 `graphffl.build_arrays`,单测逐位比较 `raw/coords/mu/sd/valid/item_ids` 与
`content_digest` 全部相等(误差 0,满足 `<1e-12`)。

## 2. 门控 L2 残差监督

- `quantized_prefix(raw_module, batch, levels=2)`:取前两级 VQ 的量化向量**累加和**;
- `L_L2 = graph_coordinate_loss(head, prefix_2, target_coords, target_valid, weight=1.0,
  delta=GRAPH_HUBER_DELTA)`;
- `l2_gated_loss = λ2 · g · L_L2`,λ2 = `0.02`,g = identity 的固定 gain `0.19803038547465807`,
  有效权重 `0.02 × g = 0.003960607709493`;
- `g=0` 分支返回与计算图断开的全零标量:总损失与不含 aux 的版本**逐位相同**(单测比较参数梯度);
- `g>0` 时 aux 对 encoder/head 的梯度非零(单测)。

## 3. 先例与预期(不是保证)

m3 v34(#951,ADOPTED)在同类 v23 形状核上加入该损失后:L1 首失 `14,163 → 11,792`(−2,371)、
hits `1,888 → 1,982`(+94)、full-SID 首失 `682 → 568`。ffl v37 的瓶颈同为 L1 首失(`15,573`),
因此 v38 的预期是恢复 L1 分配、保留 v37 的深层结构增益。该先例不构成对 ffl 的保证,最终由第二段
单卡实跑(`S_single = 2,079`,`baseline 2,049`,span 283)判定。
