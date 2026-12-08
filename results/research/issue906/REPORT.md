# Issue #906 REPORT — K_geo v28 横向迁移至 graphm4(第一段)

## 身份

| 项 | 值 |
|---|---|
| Issue | #906(body sha `108bf443…`) |
| 目标树 | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq/` |
| 复制起点 | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq` |
| repo sha | `8255c648…`;源树最后提交 `1165c4ed…` |
| 目标 | sha `61718b9fbd8c0a37cecc5227ff9f8212c103ffbb84b4061c5b70e559a5581516`、digest `407b073c…` |
| 标定 | issue553 `motif_m4_curvdiff_coords.npz` sha `b04467a7…`;gain `0.11637523745540235` |
| 规则 | `curvature_gain.geo_kernel.nonnegative_magnitude_high_dynamic_range.v28.m4` |

## 复制与零改动

17 个源文件:16 个逐字节一致,仅 `train_rqvae.py` 接线修改(ARM 常量、`geokernel_v28_m4` 导入、
`GK.load_identity()` 目标校验、mechanism/head schema);新增 `geokernel_v28_m4.py`、`curvdiff_m4.py`、
`zero_diag_m4.py`、`tests/test_geokernel_v28_m4.py`、`scripts/build_target_v28_m4.py`。
`model/*.py` 4/4 逐字节一致(`test_model_files_byte_identical_to_copy_source`)。

## 公式

与 #900 v28 完全一致:`s_abs=1−(d/scale)²`、`s_global=1−mean((b/s)²)`、`w_loc=|c|/Σ|c|`、
`s_local=Σw_loc(1−(b/s)²)`、`z=s_abs/(1+aniso)+0.5s_global+(0.5+0.5blend)s_local`、
`u=(z−median)/max(IQR/1.349,1e−6)`、`cp=2.0+0.5tanh(aniso)`、`cn=2.0+1.5nm`、
`K=exp(clip(gain·amp,−50,50))`;零曲率/零增益 `K≡1`。

## 目标核权

| 量 | 值 |
|---|---|
| valid | 9,754 |
| kernel_min | 0.792879 |
| kernel_q50 | 1.0 |
| kernel_max | 1.252257 |
| kernel_mean | 1.015103 |
| enhanced / damped | 0.4999987 / 0.4999987 |
| cap_pos / cap_neg | 2.329051 / 2.0 |
| gain | 0.1163752 |

## 验证

- `PYTEST_KERNEL.log`:14 passed(3.86 s),含 `test_formula_functions_bit_identical_to_graphwedge_v28`。
- `PYTEST_FULL.log`:52 passed(75.10 s)。
- `DDP_SMOKE.log`:`DDP_OK world=4 loss=1.63077152 coord=0.00829349`(12.76 s)。
- `BUILD_TARGET.log`:target sha/digest/valid/kernel 如上。

## 约束核对

无 `beh`;无普通全图共现扩散坐标;`c` 仅来自 issue553 冻结 m4 标定;无模体分支、无固定曲率、
无 `K_-·K_+`;未启动 Stage2/SID/Stage3/Stage4。
