# Issue #904 REPORT — K_geo v30 第一段(机制实施)

## 身份

| 项 | 值 |
|---|---|
| Issue | #904(body sha `c0cb684a…`) |
| 目标树 | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v30_rq/` |
| 复制起点 | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` |
| repo sha | `2569d96e0c`;源树最后提交 `1165c4ed…` |
| 目标 | sha `58fc9996178cb8ea677ec9488b5e6afc41d2ebe67f7bdcd8fadcaa4e60ce3506`、digest `a1f922d8…` |
| 规则 | `curvature_gain.geo_kernel.steady_peak_strong_damping.v30.wedge` |

## 复制与零改动

16 个源文件:15 个逐字节一致,仅 `train_rqvae.py` 接线修改(ARM 常量、`geokernel_v30_wedge` 导入、
`GK.load_identity()` 目标校验、head schema);新增 `geokernel_v30_wedge.py`、`curvdiff_v30.py`、
`zero_diag_v30.py`、`tests/test_geokernel_v30_wedge.py`、`scripts/build_target_v30.py`、`MECHANISM.md`。
`model/*.py` 4/4 逐字节一致(单测 `test_model_files_byte_identical_to_copy_source` 机器复验)。

## 公式

`nm = Σmax(−c,0)/Σ|c|`;`aniso = std(|c|)/mean(|c|)`;`blend = tanh(2nm)`;
`s_abs = 1 − (d/scale)²`;`s_global = 1 − mean((b/s)²)`;`w_loc = |c|/Σ|c|`;
`s_local = Σ w_loc(1 − (b/s)²)`;`z = s_abs/(1+aniso) + 0.5 s_global + (0.5+0.5 blend) s_local`;
`u = (z − median(z))/max(IQR/1.349,1e−6)`;
`cp = 1.85 + 0.35 tanh(aniso)`,`cn = 2.60 + 1.60 nm`;
`amp = cp tanh(max(u,0)/cp) + cn tanh(min(u,0)/cn)`;`K = exp(clip(gain·amp,−50,50))`。

## 目标核权

| 量 | v30 | v28(参照) |
|---|---|---|
| kernel_min | 0.344129 | 0.4183(诊断) |
| kernel_q50 | 1.000000 | 1.0000 |
| kernel_max | 1.681316 | 1.7062 |
| kernel_mean | 0.942467 | 0.9510 |
| cap_pos(全局) | 1.93604 | 2.0 + 0.5·tanh |
| cap_neg(全局) | 2.82695 | 2.0 + 1.5·nm |

## 验证

- `PYTEST_KERNEL.log`:13 passed(36.39 s)。
- `PYTEST_FULL.log`:49 passed(97.83 s)。
- `DDP_SMOKE.log`:`DDP_OK world=4 loss=1.63077152 coord=0.00829349`(15.04 s)。
- `BUILD_TARGET.log`:`valid=9913`,`median_neutral=true`。

## 约束核对

- 无 `beh` 监督;无普通全图共现扩散坐标;`c` 不来自图曲率/度数/三角闭合/Jaccard;无模体分支;
  无固定曲率;无 `K_-·K_+`。
- 未启动 Stage2/SID/Stage3/Stage4;未写入 `results/stage2_RQ-VAE` 或 `results/stage3_T5Train`。
