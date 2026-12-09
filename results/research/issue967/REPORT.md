# Issue #967 REPORT — graphffl K_geo v38 机制实施(禁训)

## 1. 实施

- 源树 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq` → `TIGER_2018_graphffl_geokernel_v38_rq`;
  16 源文件复制,新增 `geokernel_v38_ffl.py`、`curvediff_v38.py`、构建/冒烟脚本与 4 个测试文件;
  **未从 v37/#683/v23/_archive/任何已关闭候选复制文件**(v37 仅只读参考);
- `model/*.py` 4/4、`graphffl.py`、`graphcoord.py`、`graphcoord_reference.py` 逐字节一致;
- 有向核与 v37 完全同形:逐条有向 FFL 边按曲率核重加权,保留 CSR 存序与不对称,`D^-1/2` + `S+0.5S²` + SVD32;
- 新增门控 L2 监督:`quantized_prefix(levels=2)` + `l2_gated_loss(aux, g, λ2=0.02)`,
  `g = 0.19803038547465807`(固定,不学习),有效权重 `0.003960607709493`;
- 无模体分支、无查表、无双核、无 `+1` 头、无图曲率;trainer 未加梯度累积(本 Issue 禁训,
  第二段若需单卡 global 4096 再按授权加 plumbing)。

## 2. 目标

| 项 | 值 |
|---|---|
| target sha | `f118c2265b566c81b7b1f948e3d3a458bdd5026f5b770393de1ed4ebb2b8946a`(与 v37 相同) |
| target digest | `ab0bdd0293c01b017cd7b51701c9b16d3a81bdb93be9b1c8e997618c777b0b3b` |
| valid / motif edges / asymmetric edges | `6883 / 71310 / 135104` |
| Procrustes vs v37 | `1.463e-15`(raw 最大差 0.0) |
| Procrustes vs v23 | **`6.344e-05`**(≤ 6.344e-05) |
| 核 min/q50/max/mean | `0.820345/0.949840/1.195005/0.965694` |
| `K<1` 占比 | `0.589370` |

## 3. 门控 L2 监督的证据

- `quantized_prefix` 与前两级 VQ 量化向量累加和逐位一致(单测 `atol=0, rtol=0`);
- `g=0`:`l2_gated_loss` 返回与计算图断开的全零标量;总损失与不含 aux 的版本参数梯度**逐位相同**;
- `g>0`:loss 严格等于 `0.02·g·L_L2`(float32 容差),encoder/head 梯度非零;
- 先例 m3 v34(#951):L1 首失 −2,371、hits +94;ffl v37 的 L1 首失为 15,573,是本机制的目标瓶颈;
  该先例不构成保证。

## 4. 验证

- 全量 **61 passed**;变异 **8/8** 检出;容量守卫 3 passed;
- CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100);
- 零曲率 `g=0` 与冻结 `graphffl.build_arrays` 逐位相等(含 `content_digest`);
- 未启动 Stage2/SID/Stage3/Stage4。

## 5. 关闭条件

实现 + 单测 + smoke 齐全;目标与 v37 一致、Procrustes vs v23 `6.344e-05` ≤ 阈值、零曲率逐位等价、
`g=0` aux 严格为零 → 满足。建议第二段单卡 `global=4096` 实跑,判定线 `S_single=2,079`
(baseline `2,049`,span 283),报告中标注 `+30` 余量与 span 的关系。
