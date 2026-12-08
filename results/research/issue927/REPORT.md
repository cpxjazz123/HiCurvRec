# Issue #927 REPORT — graphm4 迁移 K_geo v28 + 容量感知 L1 守卫(禁训)

## 身份

| 项 | 值 |
|---|---|
| Issue | #927(body sha `0ed1a502…`) |
| 树 | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq` |
| 来源 | `graphcoord/TIGER_2018_graphm4_rq`(#906/#909 已建立该迁移树) |
| 目标 | `results/research/issue906/graphm4_geokernel_v28_coords.npz` sha `61718b9f…`,valid 9,754 |
| 机制 | v28 核原样移植;c/g 来自 issue553 标定(全正曲率) |
| 参照 | graphwedge v28 `#901` = 2,573 |

## 迁移状态(重要)

目标树**在 #906/#909 已存在**,内含 `geokernel_v28_m4.py`(v28 核)、`curvdiff_m4.py`、
`zero_diag_m4.py`、`target_identity.json` 与 issue906 目标。本次**不做重建覆盖**,而是复用该树
并补齐 #927 要求的新增项;已验证五个公式函数 `score/caps/amplitude/kernel_value/
weighted_adjacency` 与归档 graphwedge v28 **逐字节相同**(AST 源码相等),
函数级身份测试通过。`model/*.py` 4/4 与源树逐字节一致。
(#906 的 1,770 是单卡 global=1024 口径,不可与 global=4096 直接比较。)

## 核权报告(graphm4 目标)

| 量 | graphm4 v28 | graphwedge v28 |
|---|---|---|
| 有效商品 | 9,754 | 9,913 |
| curvatures | `0.06045 / 0.30880 / 0.06943 / 0.51511`(全正) | 混合符号 |
| `negative_mass` | **0.0**(负组为空) | 0.14184 |
| gain | `0.116375` | `0.405094` |
| `K` min / q50 / max / mean | `0.792879 / 1.000000 / 1.252257 / 1.015103` | `0.418298 / 1.000000 / 1.706210 / 0.950982` |
| 动态范围 | `1.579×` | `4.079×` |
| `K<1` / `K>1` 占比 | `0.5000 / 0.5000` | `0.5000 / 0.5000` |

graphm4 标定全正曲率,负组为空是机制的直接退化(单侧按公式仍产生 `K<1` 收缩,
因为 `amplitude` 的负侧由 median-neutral 的 `u<0` 产生,而非曲率符号)。

## 容量感知 L1 守卫

`L1_norm = (L1_collision − (1 − K/N)) / (K/N)`,`K=256,N=9922`;
`L1_norm > 0.5` 或 `L1_unique < 0.5K` → `COLLAPSE`。

| 输入 | L1 collision | unique | L1_norm | 判定 |
|---|---|---|---|---|
| v28 wedge(#901,2,573) | `0.9752066` | 246 | `0.03906` | **OK** |
| v35(#925) | `0.9750050` | 248 | `0.03125` | **OK** |
| 单码坍塌 | `0.9998992` | 1 | `0.9961` | **COLLAPSE** |

旧守卫 `L1>0.5` 会把 v28/v35 都误判;新守卫按容量归一后两者均 OK(D1 已修复)。

## 测试与 smoke

| 项 | 结果 |
|---|---|
| 全量(含新增守卫 8 + 变异 5) | **65 passed / 0 failed / 0 skipped** |
| CPU gloo DDP | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 单卡 CUDA | `CUDA_OK device=NVIDIA A100-SXM4-40GB loss=0.98926425` |

预存的身份测试原本指向已归档的 wedge 树路径;已改为 `_archive/...`(仅测试修复)。

## 范围

未启动 Stage2/SID 准入/Stage3/Stage4;未训练;未改核心核公式/`model/*.py`。
