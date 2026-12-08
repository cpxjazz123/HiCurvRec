# Issue #921 REPORT — K_geo v33 机制实施(禁训)

## 身份

| 项 | 值 |
|---|---|
| Issue | #921(body sha `f13b0668…`) |
| 新树 | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v33_rq`(复制自 `graphcoord/TIGER_2018_graphwedge_rq`) |
| repo sha | `d2d02bd8…`;源树最后提交 `1165c4ed…` |
| 机制 | `K=exp(clip(g·Ŝ,-50,50))`,`Ŝ=S/RMS_edges(S)`,`S=Σ w_j sign(c_j) exp(-(d_j/σ_j)^2)` |
| 先验 | `g=G_PRIOR=1.0`(固定 a-priori 单位增益,不按 test 调) |
| 目标 | sha `a91aca5c…`,digest `c9cbb301…`,valid 9,913,motif edges 230,728 |

## 复制登记

16 源文件 → 23 文件:15 恰同、1 修改(`train_rqvae.py`,仅身份/接线)、7 新增
(`geokernel_v33_wedge.py`、`curvdiff_v33.py`、`zero_diag_v33.py`、
`scripts/build_target_v33.py`、`scripts/cuda_smoke.py`、两个新测试);
`model/*.py` 4/4 逐字节一致。

## 动态范围报告(必须项)

| 量 | 值 |
|---|---|
| `RMS(S)` | `0.46554439091775374` |
| `S` min / q50 / max / mean / std | `0.06489 / 0.43296 / 0.85556 / 0.44849 / 0.12485` |
| `Ŝ` min / q25 / q50 / q75 / max / mean | `0.13939 / 0.77138 / 0.93001 / 1.12175 / 1.83775 / 0.96337` |
| `K` min / q50 / max / mean | `1.14957 / 2.53453 / 6.28240 / 2.72182` |
| 动态范围 `K_max/K_min` | **`5.464995×`** |
| v28 动态范围 | `4.078938×` |
| v33/v28 比值 | `1.3398` |
| `K<1` 边占比 | **`0.000`(0 / 230,728)** |
| `K>1` 边占比 | `1.000`(230,728 / 230,728) |
| `g_prior` 依据 | a-priori 单位增益 + RMS 归一化;与标定 log-distortion gain `0.40509` 无关,未按 test 调 |
| 目标 vs v28 坐标 | sign-aligned `0.70418`,Procrustes `0.72125` |

**有符号覆盖的如实结论:** 冻结标定下 `S` 在真实图上全正
(负曲率块权重 `0.14184` < 正曲率块合计 `0.85816`),RMS 是正缩放,不能产生 `K<1`。
根因在 `w_j=|c_j|/Σ|c|` 与四块曲率配置本身,不是归一化;按 Issue 要求量化记录,
未用 test 调参,未改 `w_j` 定义。

## 测试与 smoke

| 项 | 结果 |
|---|---|
| 机制 + 变异 | **19 passed**(5 个变异全部检出) |
| 全量 | **55 passed / 0 failed / 0 skipped** |
| CPU gloo DDP | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 单卡 CUDA | `CUDA_OK device=NVIDIA A100-SXM4-40GB loss=0.98926425` |

## 范围

未启动 Stage2/SID 准入/Stage3/Stage4;未训练;未改目标构造/归一化。
