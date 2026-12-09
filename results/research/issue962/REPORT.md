# Issue #962 REPORT — graphffl K_geo v37 机制实施(禁训)

## 实施

- 源树 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq` → `TIGER_2018_graphffl_geokernel_v37_rq`;
  16 源文件复制,新增 `geokernel_v37_ffl.py`、`curvediff_v37.py`、构建/冒烟脚本与 3 个测试文件;
- `model/*.py` 4/4、`graphffl.py`、`graphcoord.py`、`graphcoord_reference.py` **逐字节一致**;
  未从 #683/v23/任何已关闭候选复制文件(见 `COPY_MANIFEST.json`);
- 机制 = K_geo v23 统一解析核绑定 ffl 有向标定:逐条有向 FFL 边按曲率核重加权,保留 CSR 存序与不对称,
  再 `D^-1/2` 归一化 + `S+0.5S²` + SVD32;无模体分支、无查表、无双核、无 `+1` 头。

## 目标与形状

| 项 | 值 |
|---|---|
| target sha | `f118c2265b566c81b7b1f948e3d3a458bdd5026f5b770393de1ed4ebb2b8946a` |
| target digest | `ab0bdd0293c01b017cd7b51701c9b16d3a81bdb93be9b1c8e997618c777b0b3b` |
| valid / motif edges / asymmetric edges | `6883 / 71310 / 135104` |
| 曲率 / gain | `[0.6000089049339294, 0.37523549795150757, 0.6017548441886902, 0.2941867411136627]` / `0.19803039` |
| 有效权重 abs/norm/local | `0.0 / 0.5 / 1.0` |
| 核 min/q25/q50/q75/max/mean | `0.820345/0.842545/0.949840/1.080427/1.195005/0.965694` |
| enhanced / damped | `0.410630 / 0.589370` |
| spectrum top5 / effective rank | `2054.2771 / 180.5937 / ...` / `4.240253` |
| Procrustes vs v23 | **`6.344e-05`** |
| Procrustes vs 冻结 #498 | `1.326023` |
| Procrustes vs #683 嵌入 | `0.994539` |

`#683` 的 `2,321` 来自训练期可学习 `alpha,c` 的目标混合,不存在可离线对齐的静态目标;
统一解析核无法携带可学习门控而不违反约束,故按 v23 形状实现(其同 target 在 v9 为 2,437、v23 #848 为 2,292,
差异为运行方差)。详见 `FFL_SHAPE_DIAGNOSIS.md`。

## 验证

- 零曲率 `g=0`:调用冻结 `graphffl.build_arrays`,单测逐位比较 `raw/coords/mu/sd/valid/item_ids`
  与 `content_digest` 全部相等;
- 核正定有界、无自环、不对称保留(`(out-out.T).nnz > 0`)、存序赋权(`indptr/indices` 不变);
- **全量 55 passed**;6 个变异全部被显式断言捕获(`RED_PROOF.log`);
- CPU gloo `world=4` DDP smoke:`DDP_OK world=4`;单卡 CUDA smoke:`CUDA_OK`(A100);
- 容量守卫测试 4 passed(`GUARD.log`);
- 未启动 Stage2/SID/Stage3/Stage4。

## 关闭条件

`FFL_SHAPE_DIAGNOSIS.md` + v37 实现 + 单测/冒烟齐全,Procrustes `6.34e-5 < 0.05`;建议签发第二段
单卡 `global=4096` 实跑(判定线 `S_single(graphffl) = 2,079`,并标注单卡 span 283 的口径风险)。
