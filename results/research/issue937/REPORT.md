# Issue #937 REPORT — graphm4 K_geo v32(v20 形状登记,禁训)

## 结论

**PASS(第一段)**。白盒诊断定位到 v28–v31 的负迁移根因是 **m4 核形状被替换**(`abs=0.5588`、`local=0.5`、
中位数标准化 + caps 压缩),不是 caps 强度。v32 恢复 v20 形状:权重 `0/0.5/1.0`、`amplitude=tanh(z)`。

- 核统计与 v20 **逐位相同**:`0.890155/0.993614/1.110925/0.997690`,范围 `1.248012×`,enhanced `46.02%`。
- 目标 Procrustes vs v20 **`0.004349` < 0.05**;v31 为 `0.048501`。
- 坐标残差仅来自 `graphcoord.py` 代际(`mu` max `9.34e-5`,`sd` max `1.30e-6`)。

## 身份

| 项 | 值 |
|---|---|
| 新树 | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v32_rq` |
| 复制源 | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`(17→26:16 恰同、1 修改、9 新增) |
| `model/*.py` | 4/4 逐字节一致 |
| v20 helper | `zero_diag.py`、`curvdiff_m4.py` 与 v20 快照逐字节一致 |
| 目标 | sha `c95e9ba9…`,digest `b99f91be…`,valid 9,754,edges 786,506 |

## 验证

| 项 | 结果 |
|---|---|
| 机制 + 变异 + 守卫 | 28 passed(5 变异 + 零曲率守卫) |
| 全量 | **66 passed** |
| CPU gloo DDP | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 单卡 CUDA | `CUDA_OK device=NVIDIA A100-SXM4-40GB loss=0.98926425` |

## 范围

未启动 Stage2/SID/Stage3/Stage4;未训练;核心机制仅登记 v20 形状,无双核/模体分支/#604/beh/图曲率。
