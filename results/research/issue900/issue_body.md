## 严正流程约束（两段式第一段）
- **严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**；完成实施与全部只读/DDP smoke 单测后即提交并关闭本 Issue，等待定时任务白盒审查关通过后再签发第二段实跑授权。
- **复制起点规范**：必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制至 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v28_rq`，严禁从 `_archive/`、`graphcoord_curvature/`、`v27` 或任何已关闭候选复制。
- **`model/*.py` 零改动**：必须与冻结欧氏基线逐字节一致。
- **硬禁止**：禁用 `beh` 监督；完全移除普通全图共现扩散坐标；禁止用图曲率（Forman/Ollivier-Ricci/度数/三角闭合度/Jaccard 重叠阻尼）推导或初始化 `c`；禁止模体分支、禁止写死固定曲率或双核代数重写（`K_- * K_+`）。

## 诊断依据（基于 #898 v27 实跑 2,537 复盘）
- `#898`（`v27`）验证了中位数中性去截断方向有效：`graphwedge` 从 `2,497` 提升至 **`2,537`（`+40` hits，`+86` vs `#501`）**，Stage4 `PASS`、R2 `438`；但仍距 `#604 2,611` 差 74 hits，且核权上限仅 `kernel_max = 1.6587`。
- **白盒数学瓶颈定位（`w_loc` 符号抵消）**：在 `v27` 中，`nm ≈ 0.1418` 时 `blend = tanh(2 * nm) ≈ 0.276`，导致 `w_loc = (1 - blend) * (c / sum|c|) + blend * (|c| / sum|c|)` 仍有 **72.4%** 采用带符号 `c_k / sum|c|`。在双曲块（`c_k < 0`）上，较小的测地距离（`1 - r_k > 0`）被赋予负权重从而与球面块、`s_global`、`s_abs` **反向抵消**，削弱了层次树状双曲块对近邻的聚焦能力。

## 机制公式（K_geo v28 统一纯流形核，无模体分支）
仅依赖纯流形标定参数 `c`、`gain` 与块测地距离 `blocks`（中位数 `sigmas`）：
1. **非负曲率模长加权（消除双曲/球面符号内耗）**：
   - `nm = sum(max(-c, 0)) / (sum(|c|) + 1e-30)`，`aniso = std(|c|) / mean(|c|)`；
   - `w_loc = |c| / (sum(|c|) + 1e-30)`（所有流形块无论双曲或球面，短测地距离均同向增强，权重正比于各块曲率强度 `|c_k|`）；
   - `s_local = sum(w_loc * (1 - (b / s)^2))`。
2. **双曲聚焦跨块尺度与评分**：
   - `scale = (1 - nm) * q50(d_full) + nm * q35(d_full)`，`s_abs = 1 - (d_full / (scale + 1e-12))^2`；
   - `s_global = 1 - mean((b / s)^2)`；
   - `z = (1 / (1 + aniso)) * s_abs + 0.5 * s_global + (0.5 + 0.5 * tanh(2 * nm)) * s_local`。
3. **高动态范围中位数中性非对称饱和**：
   - `u = (z - median(z)) / max(IQR(z) / 1.349, 1e-6)`（确保中位数边 `K_geo = 1.0`）；
   - `cap_pos = 2.0 + 0.5 * tanh(aniso)`，`cap_neg = 2.0 + 1.5 * nm`；
   - `amp = cap_pos * tanh(max(u, 0) / cap_pos) + cap_neg * tanh(min(u, 0) / cap_neg)`；
   - `K_geo = exp(clip(gain * amp, -50, 50))`；当 `sum(|c|) == 0` 或 `gain == 0` 时显式返回 `K_geo ≡ 1.0`。

## 第一段标准验收清单（严禁训练）
1. 登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA；核验 `model/*.py` 零 diff；
2. 写清机制公式、纯流形 `c` 参数化、零曲率严格退化与正定有界性；
3. 通过全部单测：零曲率 `K≡1` 与欧氏 `build_arrays` 逐位相等、全正/混合符号兼容、去自环与显式对称、同度拓扑对照、`curvdiff` `gradcheck` 非零、零权重等价、真实 `world_size=4` DDP smoke。
