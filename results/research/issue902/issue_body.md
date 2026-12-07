## 严正流程约束（两段式第一段）
- **严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**；完成实施与全部只读/DDP smoke 单测后即提交并关闭本 Issue，等待定时任务白盒审查关通过后再签发第二段实跑授权。
- **复制起点规范**：必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制至 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v29_rq`，严禁从 `_archive/`、`graphcoord_curvature/`、`v27`/`v28` 或任何已关闭候选复制。
- **`model/*.py` 零改动**：必须与冻结欧氏基线逐字节一致。
- **硬禁止**：禁用 `beh` 监督；完全移除普通全图共现扩散坐标；禁止用图曲率（Forman/Ollivier-Ricci/度数/三角闭合度/Jaccard 重叠阻尼）推导或初始化 `c`；禁止模体分支、禁止写死固定曲率或双核代数重写（`K_- * K_+`）。

## 诊断依据（基于 #901 v28 实跑 2,573 复盘）
- `#901`（`v28`）将 `graphwedge` 推升至 **`2,573`（`+122` vs `#501`、`+76` vs `v22`、`+36` vs `v27`，超越 `R2 163 2,550` 与 `R2 123 2,566`）**，Stage4 `PASS`、R2 `440`；距 `#604 2,611` 仅差 38 hits。
- **白盒数学瓶颈定位（二次距离 `1 - r` 近邻分辨率压缩）**：
  - 在 `v28` 中，`s_abs = 1 - (d_full/scale)^2`、`s_global = 1 - mean(r)`、`s_local = sum(w_loc*(1 - r))` 均采用 `1 - r`，导致所有 `r >= 0` 均被硬顶死在 `<= 1.0`（例如 `b ∈ [0, 0.3·σ]` 全部挤在 `[0.91, 1.00]` 的 0.09 窄带内），而远距边 `r >> 1` 呈二次方发散拉大 `IQR`，从而使 `u = (z - median(z)) / (IQR/1.349)` 在正侧被压死在 `~1.6`，`kernel_max` 结构性停在 `1.7062`。

## 机制公式（K_geo v29 对数测地比值统一纯流形核，无模体分支）
仅依赖纯流形标定参数 `c`、`gain` 与块测地距离 `blocks`（中位数 `sigmas`），设 `tau = 0.1`：
1. **对数测地比值高分辨映射（替代 `1 - r` 硬顶压缩）**：
   - 块级对数比值：`phi_r = 0.5 * log((1.0 + tau) / (r + tau))`，其中 `r = (b / s)^2`（`r = 1` 时精确为 `0`；`r < 1` 时在极近邻区间保持高分辨率平滑递增；`r > 1` 时呈对数温和衰减而非二次爆炸）；
   - 全局对数比值：`r_full = (d_full / (scale + 1e-12))^2`，`s_abs = 0.5 * log((1.0 + tau) / (r_full + tau))`，其中 `scale = (1 - nm) * q50(d_full) + nm * q35(d_full)`；
   - `s_global = mean(phi_r, axis=1)`，`w_loc = |c| / (sum(|c|) + 1e-30)`，`s_local = sum(w_loc * phi_r, axis=1)`。
2. **连续加权与中位数中性饱和**：
   - `nm = sum(max(-c, 0)) / (sum(|c|) + 1e-30)`，`aniso = std(|c|) / mean(|c|)`，`blend = tanh(2 * nm)`；
   - `z = (1 / (1 + aniso)) * s_abs + 0.5 * s_global + (0.5 + 0.5 * blend) * s_local`；
   - `u = (z - median(z)) / max(IQR(z) / 1.349, 1e-6)`（确保中位数边 `K_geo = 1.0`）；
   - `cap_pos = 2.0 + 0.5 * tanh(aniso)`，`cap_neg = 2.0 + 1.5 * nm`；
   - `amp = cap_pos * tanh(max(u, 0) / cap_pos) + cap_neg * tanh(min(u, 0) / cap_neg)`；
   - `K_geo = exp(clip(gain * amp, -50, 50))`；当 `sum(|c|) == 0` 或 `gain == 0` 时显式返回 `K_geo ≡ 1.0`。

## 第一段标准验收清单（严禁训练）
1. 登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA；核验 `model/*.py` 零 diff；
2. 写清机制公式、纯流形 `c` 参数化、零曲率严格退化与正定有界性；
3. 通过全部单测：零曲率 `K≡1` 与欧氏 `build_arrays` 逐位相等、全正/混合符号兼容、去自环与显式对称、同度拓扑对照、`curvdiff` `gradcheck` 非零、零权重等价、真实 `world_size=4` DDP smoke。
