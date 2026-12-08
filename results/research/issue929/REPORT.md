# Issue #929 REPORT — K_geo v29 gain-adaptive caps(禁训)

## 身份

| 项 | 值 |
|---|---|
| Issue | #929(body sha `ee4c0086…`) |
| 新树 | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v29_rq`(复制自 `graphcoord/TIGER_2018_graphm4_rq`) |
| repo sha | `93928c36…`;源树最后提交 `1165c4ed…` |
| 目标 | sha `fbe0a71c…`,digest `71286a2c…`,valid 9,754,motif edges 786,506 |
| 机制 | v28 结构不变,仅 `caps` 随标定 gain 缩放 |

## 复制登记

17 源文件 → 26 文件:16 恰同、1 修改(`train_rqvae.py` 身份/接线)、9 新增
(`geokernel_v29_m4.py`、`curvdiff_m4.py`、`zero_diag_m4.py`、`l1_guard_capacity.py`、
`scripts/build_target_v29.py`、`scripts/cuda_smoke.py`、三个新测试);
`model/*.py` 4/4 逐字节一致。

## caps / 核权报告(必须项)

| 量 | v29 | v28(m4) | v20(m4) |
|---|---|---|---|
| gain | `0.11637523745540235` | 同 | — |
| `cap_1 / cap_2` | `1.287280 / 1.430920` | `2.0 / 2.5` | — |
| `K` min/q50/max/mean | `0.846633 / 1.000000 / 1.156954 / 1.008172` | `0.792879 / 1.0 / 1.252257 / 1.015103` | `0.890155 / 0.993614 / 1.110925 / 0.997690` |
| 动态范围 | `1.3665×` | `1.5794×` | `1.2480×` |
| `K<1` / `K>1` | `0.5 / 0.5` | `0.5 / 0.5` | — |

- **wedge 复现:** 在 `g=0.40509366091111926` 下 `cap_1=2.0`、`cap_2=2.5`,
  误差 `0.0 < 1e-6`。
- m4 caps 降到 `1.287/1.431`,核范围从 v28 的 `1.579×` 收到 `1.367×`,
  方向与 v20 的 `1.248×` 一致(更弱核)。
- 目标坐标 vs v28:sign-aligned `0.17977`,Procrustes `0.02862`。

## 测试与 smoke

| 项 | 结果 |
|---|---|
| 机制 + 变异 + 容量守卫 | **27 passed**(5 变异全检出;wedge 复现、g→0、caps 单调均过) |
| 全量 | **65 passed / 0 failed / 0 skipped** |
| CPU gloo DDP | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 单卡 CUDA | `CUDA_OK device=NVIDIA A100-SXM4-40GB loss=0.98926425` |

## 范围

未启动 Stage2/SID 准入/Stage3/Stage4;未训练;核结构除 caps 外未改。
