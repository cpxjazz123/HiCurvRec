# Issue #933 REPORT — K_geo v31 caps 幂律 p=2.0(禁训)

## 身份

| 项 | 值 |
|---|---|
| Issue | #933(body sha `140bb376…`) |
| 新树 | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v31_rq`(复制自 `graphcoord/TIGER_2018_graphm4_rq`) |
| repo sha | `ff1f031a…`;源树最后提交 `1165c4ed…` |
| 目标 | sha `91581e57…`,digest `07ff5317…`,valid 9,754,motif edges 786,506 |
| 机制 | v30 公式不变,固定先验 `p=2.0` |

## 复制登记

17 源文件 → 26 文件:16 恰同、1 修改(`train_rqvae.py` 身份/接线)、9 新增
(`geokernel_v31_m4.py`、`curvdiff_m4.py`、`zero_diag_m4.py`、`l1_guard_capacity.py`、
`scripts/build_target_v31.py`、`scripts/cuda_smoke.py`、三个新测试);
`model/*.py` 4/4 逐字节一致。

## caps / 核权报告(必须项)

| 量 | v31 | v30(p=1.315) | v20(m4) |
|---|---|---|---|
| `x=g/G_REF` | `0.287280` | 同 | — |
| `p` | `2.0` | `1.315` | — |
| `x^p` | `0.082530` | `0.193942` | — |
| `cap_1 / cap_2` | `1.082530 / 1.123795` | `1.193942 / 1.290913` | — |
| `K` min/q50/max/mean | `0.877411/1.000000/1.132548/1.007110` | `0.860520/1.0/1.145994/1.007659` | `0.890155/0.993614/1.110925/0.997690` |
| 动态范围 | **`1.290784×`** | `1.331747×` | `1.248012×` |
| 相对 v20 偏差 | **`+3.43%` ≤5%** | `+6.71%` | — |
| `K<1` / `K>1` | `0.5 / 0.5` | `0.5 / 0.5` | — |

- **wedge 复现:** `x=1` → caps `2.0/2.5`,误差 `0.0 < 1e-6`。
- **范围门:** `1.290784×` 相对 v20 `1.248012×` 偏差 **`3.43%`**,满足 ≤5%。
- 目标坐标 vs v30:Procrustes `0.021927`;vs v29:`0.028278`。

## 测试与 smoke

| 项 | 结果 |
|---|---|
| 机制 + 变异 + 容量守卫 | **28 passed**(5 变异全检出) |
| 全量 | **66 passed / 0 failed / 0 skipped** |
| CPU gloo DDP | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 单卡 CUDA | `CUDA_OK device=NVIDIA A100-SXM4-40GB loss=0.98926425` |

## 范围

未启动 Stage2/SID 准入/Stage3/Stage4;未训练;仅改固定先验 p。
