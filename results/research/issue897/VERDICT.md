# Issue #897 VERDICT — K_geo v27（graphwedge，第一段：机制实施）

## 判定

**PASS（第一段）。** 机制已按冻结公式实现，全部机制单测与真实 4 卡 DDP smoke 通过；
**未启动任何 Stage2/SID/Stage3/Stage4 训练**，`model/*.py` 与复制起点逐字节一致。
等待白盒审查后再签发第二段实跑授权。

## 验收对账

| 编号 | 结论 | 证据 |
|---|---|---|
| C1 | PASS：复制起点 `graphcoord/TIGER_2018_graphwedge_rq` → `TIGER_2018_graphwedge_geokernel_v27_rq`；16 个源文件中 **15 个逐字节一致**、仅 `train_rqvae.py` 做接线修改；新增 6 文件；`model/*.py` **4/4 零 diff**；基线 repo SHA `46339eb2…`、源树最后提交 `1165c4ed…`；冻结输入 SHA 已登记 | `COPY_MANIFEST.json`、`MECHANISM_DIFF.diff`、`TREE_SHA256SUMS.txt` |
| C2 | PASS：v27 公式逐项实现（`nm/aniso/blend`、`s_abs/s_global/s_local`、中位数中性非对称饱和、`K=exp(clip(gain·amp,−50,50))`）；`c` 仅来自 issue572 冻结校准（sha `28750276…`，gain `0.40509366…`），不由图拓扑推导；`Σ|c|=0` 或 `gain=0` 时 `K≡1`；激活核有限、正定、有界 | 目标树 `MECHANISM.md`、`geokernel_v27_wedge.py`；`test_calibration_is_frozen_and_not_graph_derived` |
| C3 | PASS：机制测试 **12 passed**；目标树全量 **48 passed / 0 failed / 0 skipped**；覆盖零曲率与欧氏 `build_arrays` 逐位相等、全正/混合符号、去自环与 `(A−Aᵀ).nnz==0`、同度拓扑对照、`curvdiff` gradcheck 非零、零权重等价、公式逐项复算、复制源 model 零 diff | `PYTEST_KERNEL.log`、`PYTEST_FULL.log` |
| C4 | PASS：真实 **world_size=4** gloo DDP smoke：`DDP_OK world=4 loss=1.63077152 coord=0.00829349`，exit 0 | `DDP_SMOKE.log` |
| C5 | PASS：未训练、无 SID 导出/准入、无 Stage3/4；无 `beh`、无全图共现扩散坐标；目标树无绝对路径；无 `results/stage2_RQ-VAE/<ARM>` 产物 | 本 VERDICT、目标树检查 |
| C6 | PASS：提交推送并关闭本 Issue（第一段） | git / issue 评论 |

## 机制摘要

- 统一纯流形核，无模体分支、无查表、无固定曲率、无 `K_- * K_+`；旧 affine envelope 已移除，
  `s_abs` 全程保留（无窄带硬清零），幅值为中位数中性非对称饱和。
- 中位数边 `u=0 → amp=0 → K=1`。
- 加权邻接按原始 CSR 存储顺序赋权，去自环后显式对称化，再进入零对角扩散构建。

## 复核

- `COPY_MANIFEST.json` 逐文件给出源/目标 sha256；`model/*.py` 与源树逐字节比较为真。
- 测试现场重算公式（`test_score_and_amplitude_match_the_frozen_formula`），并现场用
  `_two_c4` + 冻结校准跑通激活路径（零对角、正权重、有界）。
- DDP smoke 用 Stage2 解释器（python3.9）与 gloo 后端，4 进程全部 exit 0。
