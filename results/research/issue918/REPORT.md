# Issue #918 REPORT — K_geo v31 机制实施与目标构造诊断

## 身份

| 项 | 值 |
|---|---|
| Issue | #918(body sha `543e45e6…`) |
| 新树 | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v31_rq`(复制自 `graphcoord/TIGER_2018_graphwedge_rq`) |
| repo sha | `40b89882…`;源树最后提交 `1165c4ed…` |
| 对比目标 | #579 `results/research/issue579/graphwedge_riccisigned_v3_coords.npz` |
| v31 目标 | sha `8aaeb221…`,digest `b734d85a…`,valid 9,913;coords 与 v28 逐位相等 |

## 诊断

- v28 目标经自身管线复现:Procrustes `1.79e-15`;#579 权重经 v28 管线复现 #579 目标:`2.96e-11`
  → 模体邻接/扩散/`svds`/rank/符号/标准化**完全一致**。
- v28 vs #579:`0.57194`(sign-aligned)、`0.56377`(Procrustes);rank 16/32/64 = `0.311/0.564/0.527`。
- 权重:v28 `0.41830/1.00000/1.70621/0.95098`,#579 `0.90518/79.62878/248.07601/80.61846`,
  Pearson `-0.20954` → 差异全部来自双核权重。
- #749 `0.281`:v4 权重与 #579 近乎逐点相等(权重交换经同一管线即复现 #579),stock `svds` 退化
  子空间任意旋转;规范化后 v4 vs #579 `0.280→0.316`,方向错误,不能作为对齐手段。

## v31 机制

保留 v28 全部核函数(逐字节一致)与目标构造(诊断无偏差)。零曲率/零增益 `K≡1` 且与欧氏
`build_arrays` 逐位相等;`c/g` 仅来自 issue572 冻结标定。

## 测试与 smoke

| 项 | 结果 |
|---|---|
| 机制 + 变异 | 18 passed(5 个变异全部检出) |
| 全量 | 54 passed / 0 failed / 0 skipped |
| CPU gloo DDP | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 单卡 CUDA | `CUDA_OK device=NVIDIA A100-SXM4-40GB loss=0.98926425` |

## 登记

16 源文件:15 恰同、1 修改(`train_rqvae.py`)、8 新增;`model/*.py` 4/4 逐字节一致;
`COPY_MANIFEST.json`、`TREE_SHA256SUMS.txt`、`MECHANISM_DIFF.diff` 已生成。

## 结论

诊断否定“0.281 来自可对齐的构造偏差”;v31 在硬约束内保持 v28 核与构造,目标与 v28 逐位一致,
全部测试/smoke 通过。v31 vs #579 仍为 `0.5719`,原因与后续核侧提案见 `TARGET_DIFF.md`。
