# Issue #919 REPORT — K_geo v32 机制实施(禁训)

## 身份

| 项 | 值 |
|---|---|
| Issue | #919(body sha `9a28fb29…`) |
| 新树 | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v32_rq`(复制自 `graphcoord/TIGER_2018_graphwedge_rq`) |
| repo sha | `8ed7a4df…`;源树最后提交 `1165c4ed…` |
| 机制 | `K=exp(clip(g·S,-50,50))`,`S=Σ w_j sign(c_j) exp(-(d_j/σ_j)^2)`,`w_j=|c_j|/Σ|c|` |
| 标定 | issue572 `curvatures`、`block_scales`;`g=_load_gain()=0.40509366091111926` |
| 目标 | `results/research/issue919/graphwedge_geokernel_v32_coords.npz`,sha `1b066541…`,digest `b44c4e6f…`,valid 9,913 |

## 复制登记

源树 16 文件 → 目标 23 文件:15 恰同、1 修改(`train_rqvae.py`,仅身份/接线)、
7 新增(`geokernel_v32_wedge.py`、`curvdiff_v32.py`、`zero_diag_v32.py`、
`scripts/build_target_v32.py`、`scripts/cuda_smoke.py`、两个新测试);
`model/*.py` 4/4 逐字节一致。见 `COPY_MANIFEST.json`、`TREE_SHA256SUMS.txt`、`MECHANISM_DIFF.diff`。

## 核权与目标对比(9,913 valid items)

| 量 | v32 | v28 |
|---|---|---|
| kernel min / q50 / max / mean | `1.02664 / 1.19171 / 1.41422 / 1.20078` | `0.41830 / 1.00000 / 1.70621 / 0.95098` |
| dynamic range | `1.378` | `4.079` |
| enhanced / damped share | `1.000 / 0.000` | `0.500 / 0.500` |

- `S`:min `0.06489`、q50 `0.43296`、max `0.85556`、mean `0.44849`;**所有边 S>0**。
- 单负曲率块权重 `0.14184` 小于三个正曲率块合计 `0.85816`,在 `|S|≤1` 的归一化下
  无法产生 `<1` 的收缩;v32 在冻结增益下是单边增强核。
- 目标坐标 vs v28:sign-aligned mean abs `0.69934`,Procrustes `0.67779`(构造未变,差异全部来自核)。

## 动态范围不足(如实记录,未调参)

- 理论上界:`S_max=Σ_{c>0}w=0.85816`,`S_min=-Σ_{c<0}w=-0.14184`;`g=0.40509` 时
  `K∈[0.944,1.415]`,实测 `[1.0266,1.4142]`。
- 若要达到 v28 的 `4.079×` 动态范围,需 `g=ln(4.079)/(0.85556-0.06489)=1.778`;
  要达到 #579 的 `274×`,需 `g=7.10`。
- `g` 是标定/可学习标量,不受 `|S|≤1` 约束,理论上可在 Stage2 学到更大值;但在本 Issue 的
  冻结标定下无法提供双核级动态范围。按 Issue 要求记录参数上界,**未按 test 调参**。

## 测试与 smoke

| 项 | 结果 |
|---|---|
| 机制 + 变异 | **19 passed**(5 个变异全部检出) |
| 全量 | **55 passed / 0 failed / 0 skipped** |
| CPU gloo DDP | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 单卡 CUDA | `CUDA_OK device=NVIDIA A100-SXM4-40GB loss=0.98926425` |

## 范围

未启动 Stage2/SID/Stage3/Stage4;未训练;未改目标构造/归一化。
